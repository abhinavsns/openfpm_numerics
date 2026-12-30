/*
 * gemm.hpp
 *
 * Multiplication of dense matrices on the GPU with cuBLASLt
 */

#ifndef GEMM_HPP_
#define GEMM_HPP_

#include "Matrix/matrix_gpu.hpp"

#ifdef OPENFPM_HAVE_MATRIX_GPU

#include <cublas_v2.h>
#include <cublasLt.h>
#include <memory>
#include <string>

namespace openfpm
{
	inline void gemm_check(cublasStatus_t s, const char * what)
	{
		if (s != CUBLAS_STATUS_SUCCESS)
		{throw std::runtime_error(std::string("gemm: ") + what + ": " + cublasGetStatusString(s));}
	}

	/*! \brief How cuBLASLt multiplies a number format
	 *
	 * - type: cuBLASLt type
	 * - supported: true if a GPU with compute capability major.minor can multiply matrices with m columns in A
	 * - describe: set the attributes that are specific of the format
	 *
	 */
	template<typename T> struct gemm_format;

	template<> struct gemm_format<float>
	{
		static constexpr cudaDataType type = CUDA_R_32F;

		static bool supported(int major, int minor, size_t m)	{return true;}
		template<typename matrix_A, typename matrix_B> static void describe(cublasLtMatmulDesc_t desc, const matrix_A & A, const matrix_B & B) {}
	};

	template<> struct gemm_format<__half>
	{
		static constexpr cudaDataType type = CUDA_R_16F;

		static bool supported(int major, int minor, size_t m)	{return true;}
		template<typename matrix_A, typename matrix_B> static void describe(cublasLtMatmulDesc_t desc, const matrix_A & A, const matrix_B & B) {}
	};

	template<> struct gemm_format<__nv_fp8_e4m3>
	{
		static constexpr cudaDataType type = CUDA_R_8F_E4M3;

		// the columns of the result must be a multiple of 16 bytes
		static bool supported(int major, int minor, size_t m)	{return (major > 8 || (major == 8 && minor >= 9)) && m % 4 == 0;}
		template<typename matrix_A, typename matrix_B> static void describe(cublasLtMatmulDesc_t desc, const matrix_A & A, const matrix_B & B) {}
	};

#ifdef OPENFPM_HAVE_NVFP4

	template<> struct gemm_format<nvfp4>
	{
		static constexpr cudaDataType type = CUDA_R_4F_E2M1;

		static bool supported(int major, int minor, size_t m)	{return major >= 10 && m % 4 == 0;}

		template<typename matrix_A, typename matrix_B> static void describe(cublasLtMatmulDesc_t desc, const matrix_A & A, const matrix_B & B)
		{
			int32_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
			void * sA = A.getScales();
			void * sB = B.getScales();

			gemm_check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)),"set scale mode");
			gemm_check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)),"set scale mode");
			gemm_check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sA,sizeof(sA)),"set scales");
			gemm_check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sB,sizeof(sB)),"set scales");
		}
	};

#endif

	/*! \brief true if gemm can write the result in the property prp of vector_type
	 *
	 * The property must be a float, its values must be consecutive in memory, and the memory must be on the GPU
	 *
	 */
	template<unsigned int prp, typename vector_type>
	struct is_gemm_result
	{
		typedef typename vector_type::value_type value_type;
		typedef typename boost::mpl::at<typename value_type::type,boost::mpl::int_<prp>>::type type;

		static constexpr bool value = std::is_same<type,float>::value && !std::is_same<typename vector_type::Memory_type,HeapMemory>::value &&
		                              (is_layout_inte<typename vector_type::layout_base_>::value || sizeof(value_type) == sizeof(float));
	};

	template<typename T> class gemm;

	//! Multiply in the next wider format
	template<typename T, typename W = typename matrix_wider<T>::type>
	class gemm_fallback
	{
		matrix_gpu<W> A_w;
		matrix_gpu<W> B_w;
		gemm<W> mm;

	public:

		template<typename matrix_A, typename matrix_B>
		void launch(float alpha, const matrix_A & A, const matrix_B & B, float * D)
		{
			A_w.widen(A);
			B_w.widen(B);
			mm.launch(alpha,A_w,B_w,D);
		}
	};

	template<typename T>
	class gemm_fallback<T,void>
	{
	public:

		template<typename matrix_A, typename matrix_B>
		void launch(float alpha, const matrix_A & A, const matrix_B & B, float * D)
		{throw std::runtime_error("gemm: cuBLASLt cannot multiply these matrices");}
	};

	/*! \brief D = alpha * A^T * B, with A and B in the format T and D in single precision
	 *
	 * If the GPU cannot multiply the format T, A and B are converted without rounding to the next wider one:
	 * NVFP4 and FP8 to FP16, FP16 to single precision. The result is the same up to rounding, but slower. The
	 * converted matrices stay allocated until this object is destroyed. FP8 needs compute capability 8.9 and NVFP4
	 * 10.0 (Blackwell), and in both cases the number of columns of A must be a multiple of 4.
	 *
	 * The GPU sums FP8 products with a lower precision than the other formats: expect errors up to about 1e-3 of the
	 * sum of |a*b|.
	 *
	 * \tparam T number format, see matrix_gpu
	 *
	 */
	template<typename T>
	class gemm
	{
		cublasLtHandle_t lt = nullptr;
		int major = 0;
		int minor = 0;

		openfpm::vector_gpu<aggregate<unsigned char>> work;
		std::unique_ptr<gemm_fallback<T>> fallback;

		typedef std::unique_ptr<std::remove_pointer<cublasLtMatrixLayout_t>::type,cublasStatus_t (*)(cublasLtMatrixLayout_t)> layout_ptr;

		static layout_ptr layout(cudaDataType type, size_t rows, size_t cols, size_t ld)
		{
			cublasLtMatrixLayout_t l;
			gemm_check(cublasLtMatrixLayoutCreate(&l,type,rows,cols,ld),"create layout");
			return layout_ptr(l,cublasLtMatrixLayoutDestroy);
		}

		//! return false if cuBLASLt does not have an algorithm for this problem
		template<typename matrix_A, typename matrix_B>
		bool native(float alpha, const matrix_A & A, const matrix_B & B, float * D)
		{
			typedef gemm_format<T> format;

			cublasLtMatmulDesc_t d;
			gemm_check(cublasLtMatmulDescCreate(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F),"create descriptor");
			std::unique_ptr<std::remove_pointer<cublasLtMatmulDesc_t>::type,cublasStatus_t (*)(cublasLtMatmulDesc_t)> desc(d,cublasLtMatmulDescDestroy);

			int32_t trans = CUBLAS_OP_T;
			gemm_check(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)),"set transpose");
			format::describe(d,A,B);

			// The padding along the contracted dimension is zero, so it can be part of the multiplication
			size_t k = A.leadingDimension();
			size_t m = A.cols();
			size_t n = B.cols();

			auto lA = layout(format::type,k,m,k);
			auto lB = layout(format::type,k,n,k);
			auto lD = layout(CUDA_R_32F,m,n,m);

			cublasLtMatmulPreference_t p;
			gemm_check(cublasLtMatmulPreferenceCreate(&p),"create preference");
			std::unique_ptr<std::remove_pointer<cublasLtMatmulPreference_t>::type,cublasStatus_t (*)(cublasLtMatmulPreference_t)> pref(p,cublasLtMatmulPreferenceDestroy);

			size_t max_work = 64ul << 20;
			gemm_check(cublasLtMatmulPreferenceSetAttribute(p,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&max_work,sizeof(max_work)),"set workspace");

			cublasLtMatmulHeuristicResult_t res;
			int found = 0;
			cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(lt,d,lA.get(),lB.get(),lD.get(),lD.get(),p,1,&res,&found);

			if (s == CUBLAS_STATUS_NOT_SUPPORTED || (s == CUBLAS_STATUS_SUCCESS && found == 0))	{return false;}
			gemm_check(s,"search algorithm");

			if (work.size() < res.workspaceSize)	{work.resize(res.workspaceSize);}

			// the scales of the matrices are not known to cuBLASLt
			float a = alpha * A.tensorScale() * B.tensorScale();
			float beta = 0.0f;

			gemm_check(cublasLtMatmul(lt,d,&a,A.getData(),lA.get(),B.getData(),lB.get(),&beta,D,lD.get(),D,lD.get(),&res.algo,
			                          (res.workspaceSize != 0)?work.template getDeviceBuffer<0>():nullptr,res.workspaceSize,0),"multiply");

			return true;
		}

	public:

		gemm()
		{
			int dev = 0;
			cudaGetDevice(&dev);
			cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);
			cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev);

			gemm_check(cublasLtCreate(&lt),"create cuBLASLt handle");
		}

		~gemm()	{cublasLtDestroy(lt);}

		gemm(const gemm &) = delete;
		gemm & operator=(const gemm &) = delete;

		//! Start the multiplication, D is a device pointer with space for A.cols() x B.cols() floats. See multiply
		template<typename Memory_A, typename Memory_B>
		bool launch(float alpha, const matrix_gpu<T,Memory_A> & A, const matrix_gpu<T,Memory_B> & B, float * D)
		{
			if (gemm_format<T>::supported(major,minor,A.cols()) && native(alpha,A,B,D))	{return true;}

			if (fallback == nullptr)	{fallback.reset(new gemm_fallback<T>());}
			fallback->launch(alpha,A,B,D);

			return false;
		}

		/*! \brief D = alpha * A^T * B
		 *
		 * \param alpha factor
		 * \param A matrix K x M
		 * \param B matrix K x N
		 * \param D column-major matrix M x N in the property prp, it is resized
		 *
		 * \return true if the GPU multiplied in the format T, false if it used a wider one
		 *
		 */
		template<unsigned int prp, typename Memory_A, typename Memory_B, typename vector_type>
		bool multiply(float alpha, const matrix_gpu<T,Memory_A> & A, const matrix_gpu<T,Memory_B> & B, vector_type & D)
		{
			static_assert(is_gemm_result<prp,vector_type>::value,"The result must be a float property of a GPU vector, with the values consecutive in memory (vector_gpu)");

			if (A.rows() != B.rows())	{throw std::runtime_error("gemm: A and B have a different number of rows");}

			D.resize(A.cols()*B.cols());
			if (D.size() == 0)	{return false;}

			// empty sum
			if (A.rows() == 0)
			{
				cudaMemset(D.template getDeviceBuffer<prp>(),0,D.size()*sizeof(float));
				return false;
			}

			bool done = launch(alpha,A,B,(float *)D.template getDeviceBuffer<prp>());

			cudaDeviceSynchronize();

			return done;
		}
	};
}

#endif

#endif /* GEMM_HPP_ */
