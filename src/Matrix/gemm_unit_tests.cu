#include "config.h"
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <random>
#include "Matrix/gemm.hpp"

#ifdef OPENFPM_HAVE_MATRIX_GPU

// The result must be a float, consecutive in memory and on the GPU
static_assert(openfpm::is_gemm_result<0,openfpm::vector_gpu<aggregate<float>>>::value,"");
static_assert(openfpm::is_gemm_result<1,openfpm::vector_gpu<aggregate<double,float>>>::value,"");
static_assert(openfpm::is_gemm_result<0,openfpm::vector_gpu_lin<aggregate<float>>>::value,"");
static_assert(!openfpm::is_gemm_result<0,openfpm::vector_gpu<aggregate<double,float>>>::value,"");
static_assert(!openfpm::is_gemm_result<0,openfpm::vector_gpu<aggregate<float[3]>>>::value,"");
static_assert(!openfpm::is_gemm_result<0,openfpm::vector_gpu_lin<aggregate<float,float>>>::value,"");
static_assert(!openfpm::is_gemm_result<0,openfpm::vector<aggregate<float>>>::value,"");

typedef openfpm::vector_gpu<aggregate<float>> matrix_vector;

inline void gemm_test_fill(matrix_vector & v, size_t n, float mag, std::mt19937 & gen)
{
	std::uniform_real_distribution<float> dis(-1.0f,1.0f);

	v.resize(n);
	for (size_t i = 0 ; i < n ; i++)	{v.template get<0>(i) = mag*dis(gen);}
	v.template hostToDevice<0>();
}

inline void gemm_test_capability(int & major, int & minor)
{
	int dev = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);
	cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev);
}

// Compare D (on host) with 2*A^T*B on CPU, from the values that the matrices contain. tol is relative to the sum of |a*b|
template<typename matrix, typename vector_type, unsigned int prp>
void gemm_test_reference(const matrix & A, const matrix & B, vector_type & D, double tol = 1e-5)
{
	const size_t K = A.rows(), M = A.cols(), N = B.cols();

	matrix_vector Aq, Bq;
	A.template toVector<0>(Aq);
	B.template toVector<0>(Bq);
	Aq.template deviceToHost<0>();
	Bq.template deviceToHost<0>();

	BOOST_REQUIRE_EQUAL(D.size(),M*N);
	for (size_t n = 0 ; n < N ; n++)
	{
		for (size_t m = 0 ; m < M ; m++)
		{
			double ref = 0.0, mag = 0.0;
			for (size_t k = 0 ; k < K ; k++)
			{
				double p = 2.0*Aq.template get<0>(k + m*K)*Bq.template get<0>(k + n*K);
				ref += p;
				mag += std::fabs(p);
			}
			BOOST_REQUIRE_SMALL(D.template get<prp>(m + n*M) - ref,mag*tol + 1e-30);
		}
	}
}

/*! \brief Conversion and multiplication in the format T
 *
 * \param tol largest error of the conversion, relative to the largest value of the matrix
 * \param native true if the GPU can multiply T
 * \param any_size true if it can do it for every number of columns
 * \param native_tol largest error of the multiplication when the GPU does it in the format T
 *
 */
template<typename T>
void gemm_test(float tol, bool native, bool any_size, double native_tol = 1e-5)
{
	gpu::ofp_context_t gpuContext;
	openfpm::gemm<T> mm;
	std::mt19937 gen(3);

	// more than one tile of scales in both directions, and sizes that need padding
	const size_t size[5][3] = {{256,160,192},{100,132,30},{64,33,7},{1,1,1},{17,4,5}};

	for (auto & s : size)
	{
		size_t K = s[0], M = s[1], N = s[2];

		matrix_vector A, B, r;
		gemm_test_fill(A,K*M,100.0f,gen);
		gemm_test_fill(B,K*N,0.01f,gen);

		openfpm::matrix_gpu<T> Am, Bm;
		Am.template fromVector<0>(A,K,M,gpuContext);
		Bm.template fromVector<0>(B,K,N,gpuContext);

		BOOST_REQUIRE_EQUAL(Am.rows(),K);
		BOOST_REQUIRE_EQUAL(Am.cols(),M);

		Am.template toVector<0>(r);
		r.template deviceToHost<0>();
		BOOST_REQUIRE_EQUAL(r.size(),A.size());
		for (size_t i = 0 ; i < A.size() ; i++)
		{BOOST_REQUIRE_SMALL(r.template get<0>(i) - A.template get<0>(i),100.0f*tol + 1e-30f);}

		// not the first property, the other one must not change
		openfpm::vector_gpu<aggregate<double,float>> D;
		D.resize(M*N);
		for (size_t i = 0 ; i < D.size() ; i++)	{D.template get<0>(i) = i;}
		D.template hostToDevice<0>();

		bool done = mm.template multiply<1>(2.0f,Am,Bm,D);
		BOOST_REQUIRE_EQUAL(done,native && (any_size || M % 4 == 0));

		D.template deviceToHost<0,1>();
		gemm_test_reference<openfpm::matrix_gpu<T>,decltype(D),1>(Am,Bm,D,done?native_tol:1e-5);
		for (size_t i = 0 ; i < D.size() ; i++)	{BOOST_REQUIRE_EQUAL(D.template get<0>(i),(double)i);}
	}

	// copies are independent
	matrix_vector A, D, rA, rB;
	gemm_test_fill(A,64*8,1.0f,gen);
	openfpm::matrix_gpu<T> Am, Bm, empty;
	Am.template fromVector<0>(A,64,8,gpuContext);
	{
		openfpm::matrix_gpu<T> tmp(Am);
		Bm = tmp;
		openfpm::matrix_gpu<T> none(empty);
		BOOST_REQUIRE_EQUAL(none.rows(),0);
		tmp.template fromVector<0>(A,8,64,gpuContext);
	}
	Am.template toVector<0>(rA);
	Bm.template toVector<0>(rB);
	rA.template deviceToHost<0>();
	rB.template deviceToHost<0>();
	for (size_t i = 0 ; i < A.size() ; i++)
	{
		BOOST_REQUIRE_SMALL(rA.template get<0>(i) - A.template get<0>(i),tol + 1e-30f);
		BOOST_REQUIRE_EQUAL(rA.template get<0>(i),rB.template get<0>(i));
	}
	bool done = mm.template multiply<0>(2.0f,Am,Bm,D);
	D.template deviceToHost<0>();
	gemm_test_reference<openfpm::matrix_gpu<T>,matrix_vector,0>(Am,Bm,D,done?native_tol:1e-5);

	// different number of rows, and a vector too small
	Bm.resize(65,8);
	BOOST_REQUIRE_THROW(mm.template multiply<0>(1.0f,Am,Bm,D),std::runtime_error);
	BOOST_REQUIRE_THROW(Am.template fromVector<0>(A,64,9,gpuContext),std::runtime_error);

	// no rows: the sum is empty
	Am.resize(0,3);
	Bm.resize(0,2);
	mm.template multiply<0>(1.0f,Am,Bm,D);
	D.template deviceToHost<0>();
	BOOST_REQUIRE_EQUAL(D.size(),6);
	for (size_t i = 0 ; i < D.size() ; i++)	{BOOST_REQUIRE_EQUAL(D.template get<0>(i),0.0f);}
}

BOOST_AUTO_TEST_SUITE( gemm_tests )

BOOST_AUTO_TEST_CASE( gemm_float )
{
	gemm_test<float>(0.0f,true,true);
}

BOOST_AUTO_TEST_CASE( gemm_fp16 )
{
	gemm_test<__half>(1.0f/2048.0f,true,true);
}

BOOST_AUTO_TEST_CASE( gemm_fp8 )
{
	int major = 0, minor = 0;
	gemm_test_capability(major,minor);

	// the GPU sums FP8 products with a lower precision, the largest error measured on a RTX 4080 SUPER is 1e-3
	gemm_test<__nv_fp8_e4m3>(1.0f/16.0f,major > 8 || (major == 8 && minor >= 9),false,1.0/512.0);
}

BOOST_AUTO_TEST_CASE( gemm_fp16_fallback )
{
	// the GPUs that can run this test multiply FP16, so call the fallback directly
	gpu::ofp_context_t gpuContext;
	std::mt19937 gen(5);

	matrix_vector A, B, D;
	gemm_test_fill(A,50*7,1e10f,gen);
	gemm_test_fill(B,50*3,1e-10f,gen);

	openfpm::matrix_gpu<__half> Am, Bm;
	Am.fromVector<0>(A,50,7,gpuContext);
	Bm.fromVector<0>(B,50,3,gpuContext);

	D.resize(7*3);
	openfpm::gemm_fallback<__half> mm;
	mm.launch(2.0f,Am,Bm,(float *)D.template getDeviceBuffer<0>());
	cudaDeviceSynchronize();
	D.template deviceToHost<0>();

	gemm_test_reference<openfpm::matrix_gpu<__half>,matrix_vector,0>(Am,Bm,D);
}

#ifdef OPENFPM_HAVE_NVFP4

BOOST_AUTO_TEST_CASE( gemm_nvfp4 )
{
	int major = 0, minor = 0;
	gemm_test_capability(major,minor);

	// largest step of E2M1 is 2 on 6 (error 1/6), plus the rounding of the scale (1/16)
	gemm_test<openfpm::nvfp4>(1.0f/6.0f + 1.0f/16.0f,major >= 10,false);
}

BOOST_AUTO_TEST_CASE( gemm_nvfp4_widen_is_exact )
{
	gpu::ofp_context_t gpuContext;
	std::mt19937 gen(7);

	// blocks with very different magnitude, so that the full range of the scales is used
	const size_t K = 256, M = 130;
	matrix_vector A, r4, r16;
	gemm_test_fill(A,K*M,1.0f,gen);
	for (size_t i = 0 ; i < A.size() ; i++)	{A.template get<0>(i) *= std::pow(2.0f,-(float)((i / 16) % 20));}
	A.template hostToDevice<0>();

	openfpm::matrix_gpu<openfpm::nvfp4> A4;
	openfpm::matrix_gpu<__half> A16;
	A4.fromVector<0>(A,K,M,gpuContext);
	A16.widen(A4);

	A4.toVector<0>(r4);
	A16.toVector<0>(r16);
	r4.template deviceToHost<0>();
	r16.template deviceToHost<0>();

	for (size_t i = 0 ; i < A.size() ; i++)	{BOOST_REQUIRE_EQUAL(r4.template get<0>(i),r16.template get<0>(i));}
}

#endif

BOOST_AUTO_TEST_SUITE_END()

#endif
