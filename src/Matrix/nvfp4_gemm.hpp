/*
 * nvfp4_gemm.hpp
 *
 * Matrix multiplication of NVFP4 matrices with cuBLASLt
 */

#ifndef NVFP4_GEMM_HPP_
#define NVFP4_GEMM_HPP_

#include "Vector/cuda/nvfp4_gpu.hpp"

#ifdef OPENFPM_HAVE_NVFP4

#include <cublas_v2.h>
#include <cublasLt.h>
#include <memory>
#include <string>

/*! \brief D = alpha * A^T * B, with A and B in NVFP4 and D in single precision
 *
 * cuBLASLt multiplies NVFP4 matrices only on GPUs with compute capability 10.0 or newer (Blackwell).
 * On the other GPUs A and B are decoded and multiplied in single precision, the result is the same up
 * to rounding, without the gain in speed.
 *
 */
class nvfp4_gemm
{
	cublasHandle_t handle = nullptr;
	cublasLtHandle_t lt = nullptr;
	bool blackwell = false;

	openfpm::vector_gpu<aggregate<float>> A_f;
	openfpm::vector_gpu<aggregate<float>> B_f;
	openfpm::vector_gpu<aggregate<unsigned char>> work;

	static void check(cublasStatus_t s, const char * what)
	{
		if (s != CUBLAS_STATUS_SUCCESS)
		{throw std::runtime_error(std::string("nvfp4_gemm: ") + what + ": " + cublasGetStatusString(s));}
	}

	template<typename T>
	static void set(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr, T val)
	{
		check(cublasLtMatmulDescSetAttribute(desc,attr,&val,sizeof(val)),"set attribute");
	}

	typedef std::unique_ptr<std::remove_pointer<cublasLtMatrixLayout_t>::type,cublasStatus_t (*)(cublasLtMatrixLayout_t)> layout_ptr;

	static layout_ptr layout(cudaDataType type, size_t rows, size_t cols, size_t ld)
	{
		cublasLtMatrixLayout_t l;
		check(cublasLtMatrixLayoutCreate(&l,type,rows,cols,ld),"create layout");
		return layout_ptr(l,cublasLtMatrixLayoutDestroy);
	}

	//! return false if cuBLASLt does not have an algorithm for this problem
	bool native(float alpha, const openfpm::nvfp4_gpu & A, const openfpm::nvfp4_gpu & B, float * D)
	{
		cublasLtMatmulDesc_t d;
		check(cublasLtMatmulDescCreate(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F),"create descriptor");
		std::unique_ptr<std::remove_pointer<cublasLtMatmulDesc_t>::type,cublasStatus_t (*)(cublasLtMatmulDesc_t)> desc(d,cublasLtMatmulDescDestroy);

		set<int32_t>(d,CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
		set<int32_t>(d,CUBLASLT_MATMUL_DESC_TRANSB,CUBLAS_OP_N);
		set<int32_t>(d,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
		set<int32_t>(d,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
		set<void *>(d,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,A.getScales());
		set<void *>(d,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,B.getScales());

		// The padding along the contracted dimension is zero, so it can be part of the multiplication
		size_t k = A.leadingDimension();
		size_t m = A.outer();
		size_t n = B.outer();

		auto lA = layout(CUDA_R_4F_E2M1,k,m,k);
		auto lB = layout(CUDA_R_4F_E2M1,k,n,k);
		auto lD = layout(CUDA_R_32F,m,n,m);

		cublasLtMatmulPreference_t p;
		check(cublasLtMatmulPreferenceCreate(&p),"create preference");
		std::unique_ptr<std::remove_pointer<cublasLtMatmulPreference_t>::type,cublasStatus_t (*)(cublasLtMatmulPreference_t)> pref(p,cublasLtMatmulPreferenceDestroy);

		size_t max_work = 64ul << 20;
		check(cublasLtMatmulPreferenceSetAttribute(p,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&max_work,sizeof(max_work)),"set workspace");

		cublasLtMatmulHeuristicResult_t res;
		int found = 0;
		cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(lt,d,lA.get(),lB.get(),lD.get(),lD.get(),p,1,&res,&found);

		if (s == CUBLAS_STATUS_NOT_SUPPORTED || (s == CUBLAS_STATUS_SUCCESS && found == 0))	{return false;}
		check(s,"search algorithm");

		if (work.size() < res.workspaceSize)	{work.resize(res.workspaceSize);}

		// the scales of the containers are not known to cuBLASLt
		float a = alpha * A.tensorScale() * B.tensorScale();
		float beta = 0.0f;

		check(cublasLtMatmul(lt,d,&a,A.getData(),lA.get(),B.getData(),lB.get(),&beta,D,lD.get(),D,lD.get(),&res.algo,
		                     (res.workspaceSize != 0)?work.template getDeviceBuffer<0>():nullptr,res.workspaceSize,0),"multiply");

		return true;
	}

public:

	nvfp4_gemm()
	{
		int dev = 0, major = 0;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);
		blackwell = major >= 10;

		check(cublasCreate(&handle),"create cuBLAS handle");
		check(cublasLtCreate(&lt),"create cuBLASLt handle");
	}

	~nvfp4_gemm()
	{
		cublasLtDestroy(lt);
		cublasDestroy(handle);
	}

	nvfp4_gemm(const nvfp4_gemm &) = delete;
	nvfp4_gemm & operator=(const nvfp4_gemm &) = delete;

	/*! \brief D = alpha * A^T * B
	 *
	 * \param alpha factor
	 * \param A matrix K x M (inner x outer)
	 * \param B matrix K x N (inner x outer). To use NVFP4 on the GPU M must be a multiple of 4
	 * \param D column-major matrix M x N in the property prp, it is resized
	 *
	 * \return true if the multiplication run in NVFP4, false if it run in single precision
	 *
	 */
	template<unsigned int prp, typename vector_type>
	bool multiply(float alpha, const openfpm::nvfp4_gpu & A, const openfpm::nvfp4_gpu & B, vector_type & D)
	{
		if (A.inner() != B.inner())	{throw std::runtime_error("nvfp4_gemm: A and B have a different number of rows");}
		if (!A.isMatrix() || !B.isMatrix())	{throw std::runtime_error("nvfp4_gemm: encode A and B with encodeMatrix");}

		size_t k = A.inner();
		size_t m = A.outer();
		size_t n = B.outer();

		D.resize(m*n);
		if (m*n == 0)	{return false;}

		float * D_ptr = (float *)D.template getDeviceBuffer<prp>();

		bool done = false;
		if (blackwell && k != 0 && m % 4 == 0)	{done = native(alpha,A,B,D_ptr);}

		if (!done)
		{
			A.template decodeMatrix<0>(A_f);
			B.template decodeMatrix<0>(B_f);

			float beta = 0.0f;
			int ld = (k == 0)?1:k;
			check(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&alpha,(float *)A_f.template getDeviceBuffer<0>(),ld,
			                  (float *)B_f.template getDeviceBuffer<0>(),ld,&beta,D_ptr,m),"multiply in single precision");
		}

		cudaDeviceSynchronize();

		return done;
	}
};

#endif

#endif /* NVFP4_GEMM_HPP_ */
