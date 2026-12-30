/*
 * matrix_gpu.hpp
 *
 * Dense column-major matrices on the GPU in single precision, FP16, FP8 or NVFP4
 */

#ifndef MATRIX_GPU_HPP_
#define MATRIX_GPU_HPP_

#include "Vector/cuda/nvfp4_gpu.hpp"

// cuda_fp8.h exists from CUDA 11.8
#if defined(OPENFPM_HAVE_GPU_BLOCK_ACCESS) && defined(CUDART_VERSION) && CUDART_VERSION >= 11080

#define OPENFPM_HAVE_MATRIX_GPU

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace openfpm
{
	/*! \brief Storage of a number format
	 *
	 * - storage: type in memory
	 * - pad: the rows are padded with zeros to a multiple of it, 16 bytes is what the Tensor Cores prefer
	 * - max: the values are scaled to be smaller than it, 0 if the format does not need a scale
	 *
	 */
	template<typename T> struct matrix_format;

	template<> struct matrix_format<float>
	{
		typedef float storage;
		static constexpr size_t pad = 4;
		static constexpr float max = 0.0f;
	};

	template<> struct matrix_format<__half>
	{
		typedef unsigned short storage;
		static constexpr size_t pad = 8;
		static constexpr float max = 32768.0f;
	};

	template<> struct matrix_format<__nv_fp8_e4m3>
	{
		typedef unsigned char storage;
		static constexpr size_t pad = 16;
		static constexpr float max = 448.0f;
	};

	//! Smallest format that contain all the values of T exactly and that more GPUs can multiply, void for float
	template<typename T> struct matrix_wider	{typedef __half type;};
	template<> struct matrix_wider<__half>	{typedef float type;};
	template<> struct matrix_wider<float>	{typedef void type;};

	//! Kernel view of matrix_gpu
	template<typename T>
	class matrix_gpu_ker
	{
		T * data;
		size_t n_rows;
		size_t n_cols;
		size_t ld;
		float t_scale;

	public:

		matrix_gpu_ker(T * data, size_t n_rows, size_t n_cols, size_t ld, float t_scale)
		:data(data),n_rows(n_rows),n_cols(n_cols),ld(ld),t_scale(t_scale)
		{}

		__device__ __host__ size_t rows() const {return n_rows;}
		__device__ __host__ size_t cols() const {return n_cols;}

		//! element (i,j) without the scale of the matrix
		__device__ float getUnscaled(size_t i, size_t j) const	{return (float)data[i + j*ld];}
		__device__ void setUnscaled(size_t i, size_t j, float val)	{data[i + j*ld] = T(val);}

		__device__ float get(size_t i, size_t j) const	{return getUnscaled(i,j) * t_scale;}
		__device__ void set(size_t i, size_t j, float val)	{setUnscaled(i,j,val / t_scale);}
	};

	//! Copy the n_rows x n_cols elements of src
	template<bool scaled, typename src_type, typename dst_type>
	__global__ void matrix_copy(src_type src, dst_type dst, size_t n_rows, size_t n_cols)
	{
		size_t e = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

		if (e >= n_rows * n_cols)	{return;}

		size_t i = e % n_rows;
		size_t j = e / n_rows;

		if constexpr (scaled)	{dst.set(i,j,src.get(i,j));}
		else	{dst.setUnscaled(i,j,src.getUnscaled(i,j));}
	}

	/*! \brief Dense column-major matrix on the GPU
	 *
	 * Use gemm<T> to multiply them.
	 *
	 * \tparam T number format: float, __half, __nv_fp8_e4m3 or openfpm::nvfp4 (CUDA 13)
	 * \tparam Memory allocator to use
	 *
	 */
	template<typename T, typename Memory = CudaMemory>
	class matrix_gpu
	{
		typedef matrix_format<T> format;
		typedef typename format::storage storage;
		typedef openfpm::vector<aggregate<storage>,Memory,memory_traits_inte> buffer;

		static_assert(sizeof(storage) == sizeof(T),"The storage does not match the number format");

		buffer data;
		gpu_abs_max abs_max;

		size_t n_rows = 0;
		size_t n_cols = 0;
		size_t ld = 0;
		float t_scale = 1.0f;

	public:

		//! Set the size, all the elements are zero
		void resize(size_t rows, size_t cols)
		{
			n_rows = rows;
			n_cols = cols;
			ld = (rows + format::pad - 1) / format::pad * format::pad;
			t_scale = 1.0f;

			data.resize(ld * cols);

			if (data.size() == 0)	{return;}

			// the padding must be zero
			cudaError_t e = cudaMemset(getData(),0,data.size()*sizeof(T));
			if (e != cudaSuccess)	{throw std::runtime_error(std::string("matrix_gpu: ") + cudaGetErrorString(e));}
		}

		/*! \brief Copy the property prp of a vector (on device), it contain rows x cols elements in column-major order
		 *
		 * \param v vector
		 * \param rows
		 * \param cols
		 * \param gpuContext
		 *
		 */
		template<unsigned int prp, typename vector_type>
		void fromVector(vector_type & v, size_t rows, size_t cols, gpu::ofp_context_t & gpuContext)
		{
			auto src = make_gpu_dense_access<prp>(v,rows,rows*cols);

			resize(rows,cols);

			if (rows == 0 || cols == 0)	{return;}

			if constexpr (format::max != 0.0f)
			{
				float max = abs_max(src,rows,cols,gpuContext);

				// a power of two does not add rounding errors
				if (max > 0.0f)	{t_scale = std::exp2(std::ceil(std::log2(max / format::max)));}

				// everything is (almost) zero
				if (t_scale < std::numeric_limits<float>::min())	{t_scale = 1.0f;}
			}

			auto ite = gpu_linear_iterator(rows*cols);
			CUDA_LAUNCH(matrix_copy<true>,ite,src,toKernel(),rows,cols);
		}

		//! Copy to the property prp of a vector (on device) in column-major order, the vector is resized
		template<unsigned int prp, typename vector_type>
		void toVector(vector_type & v) const
		{
			v.resize(n_rows*n_cols);

			if (v.size() == 0)	{return;}

			auto dst = make_gpu_dense_access<prp>(v,n_rows,n_rows*n_cols);

			auto ite = gpu_linear_iterator(n_rows*n_cols);
			CUDA_LAUNCH(matrix_copy<true>,ite,toKernel(),dst,n_rows,n_cols);
		}

		//! Copy a matrix in a smaller format, without rounding
		template<typename U, typename Memory_src>
		void widen(const matrix_gpu<U,Memory_src> & src)
		{
			static_assert(std::is_same<typename matrix_wider<U>::type,T>::value,"The format does not contain the values of the source");

			resize(src.rows(),src.cols());
			t_scale = src.tensorScale();

			if (n_rows == 0 || n_cols == 0)	{return;}

			auto ite = gpu_linear_iterator(n_rows*n_cols);
			CUDA_LAUNCH(matrix_copy<false>,ite,src.toKernel(),toKernel(),n_rows,n_cols);
		}

		size_t rows() const {return n_rows;}
		size_t cols() const {return n_cols;}

		//! rows with the padding
		size_t leadingDimension() const {return ld;}

		//! scale of the full matrix
		float tensorScale() const {return t_scale;}

		//! memory used on the device
		size_t bytesOnDevice() const {return data.size()*sizeof(T);}

		void * getData() const {return const_cast<buffer &>(data).template getDeviceBuffer<0>();}

		matrix_gpu_ker<T> toKernel() const	{return matrix_gpu_ker<T>((T *)getData(),n_rows,n_cols,ld,t_scale);}
	};

#ifdef OPENFPM_HAVE_NVFP4

	//! Kernel view of a matrix in NVFP4, it can only be read element by element
	template<>
	class matrix_gpu_ker<nvfp4> : public nvfp4_gpu_ker<nvfp4_tiled>
	{
	public:

		matrix_gpu_ker(const nvfp4_gpu_ker<nvfp4_tiled> & v)	:nvfp4_gpu_ker<nvfp4_tiled>(v) {}

		__device__ __host__ size_t rows() const {return this->inner();}
		__device__ __host__ size_t cols() const {return this->outer();}
	};

	//! Matrix in NVFP4: blocks of 16 consecutive rows share one scale
	template<typename Memory>
	class matrix_gpu<nvfp4,Memory> : public nvfp4_base<nvfp4_tiled,Memory>
	{
	public:

		//! Set the size, all the elements are zero
		void resize(size_t rows, size_t cols)	{this->resize_impl(rows,cols);}

		//! Copy the property prp of a vector (on device), it contain rows x cols elements in column-major order
		template<unsigned int prp, typename vector_type>
		void fromVector(vector_type & v, size_t rows, size_t cols, gpu::ofp_context_t & gpuContext)
		{
			this->encode_impl(make_gpu_dense_access<prp>(v,rows,rows*cols),rows,cols,gpuContext);
		}

		//! Copy to the property prp of a vector (on device) in column-major order, the vector is resized
		template<unsigned int prp, typename vector_type>
		void toVector(vector_type & v) const
		{
			v.resize(rows()*cols());

			this->decode_impl(make_gpu_dense_access<prp>(v,rows(),rows()*cols()));
		}

		size_t rows() const {return this->inner_impl();}
		size_t cols() const {return this->outer_impl();}

		matrix_gpu_ker<nvfp4> toKernel() const	{return matrix_gpu_ker<nvfp4>(this->view());}
	};

#endif
}

#endif

#endif /* MATRIX_GPU_HPP_ */
