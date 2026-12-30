#include "config.h"
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>
#include <random>
#include "Matrix/nvfp4_gemm.hpp"

#ifdef OPENFPM_HAVE_NVFP4

BOOST_AUTO_TEST_SUITE( nvfp4_gemm_tests )

BOOST_AUTO_TEST_CASE( nvfp4_gemm_against_reference )
{
	gpu::ofp_context_t gpuContext;
	nvfp4_gemm gemm;

	int dev = 0, major = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);

	std::mt19937 gen(3);
	std::uniform_real_distribution<float> dis(-1.0f,1.0f);

	// more than one tile of scales in both directions, and sizes that need padding
	const size_t size[2][3] = {{256,160,192},{100,132,30}};

	for (auto & s : size)
	{
		size_t K = s[0], M = s[1], N = s[2];

		openfpm::vector_gpu<aggregate<float>> A, B, D, Aq, Bq;
		A.resize(K*M);
		B.resize(K*N);
		for (size_t i = 0 ; i < A.size() ; i++)	{A.template get<0>(i) = 100.0f*dis(gen);}
		for (size_t i = 0 ; i < B.size() ; i++)	{B.template get<0>(i) = 0.01f*dis(gen);}
		A.template hostToDevice<0>();
		B.template hostToDevice<0>();

		openfpm::nvfp4_gpu A4, B4;
		A4.encodeMatrix<0>(A,K,M,gpuContext);
		B4.encodeMatrix<0>(B,K,N,gpuContext);

		bool native = gemm.multiply<0>(2.0f,A4,B4,D);
		BOOST_REQUIRE_EQUAL(native,major >= 10);
		D.template deviceToHost<0>();

		// reference on CPU, from the values that the NVFP4 matrices contain
		A4.decodeMatrix<0>(Aq);
		B4.decodeMatrix<0>(Bq);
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
				BOOST_REQUIRE_SMALL(D.template get<0>(m + n*M) - ref,mag*1e-5);
			}
		}
	}
}

BOOST_AUTO_TEST_SUITE_END()

#endif
