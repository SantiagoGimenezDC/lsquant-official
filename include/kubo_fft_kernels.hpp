#ifndef KUBO_FFT_KERNELS_HPP
#define KUBO_FFT_KERNELS_HPP

// Shared FFT kernels of the fast Chebyshev Kubo method: given the stored
// Chebyshev vectors L_m (left / "bra" side) and R_m (right / "ket" side),
// accumulate into r_data the energy-resolved dot products on the nump-point
// grid E_k = cos(pi (2k + 1/2) / nump):
//   bastin    : r_data[0..nump)  += p(E),   r_data[nump..2nump) += w(E)
//   greenwood : r_data[0..nump)  += Re[ delta-series(L) . delta-series(R) ]
// Rows (vector components) are split over OpenMP threads; each kernel keeps
// one batched FFTW plan, built once with FFTW_MEASURE and executed per thread
// with fftw_execute_dft.

#include <complex>
#include <vector>
#include <cstddef>
#include <fftw3.h>

namespace chebyshev {
namespace fft_kernels {

typedef std::complex<double> cplx;

double jackson(int m, int M);

// (2 - delta_m0) g_m^Jackson exp(i pi m / (2 nump)),  m = 0..M-1
std::vector<cplx> pre_factors(int M, int nump);

void bastin(const std::vector<const cplx*>& L, const std::vector<const cplx*>& R,
            size_t rows, int nump, const std::vector<cplx>& pre_factors,
            fftw_plan& plan, int& plan_nump, cplx* r_data);

void greenwood(const std::vector<const cplx*>& L, const std::vector<const cplx*>& R,
               size_t rows, int nump, const std::vector<cplx>& pre_factors,
               fftw_plan& plan, int& plan_nump, cplx* r_data);

}
}
#endif
