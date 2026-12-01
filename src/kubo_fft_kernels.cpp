#include "kubo_fft_kernels.hpp"
#include <cmath>
#include <algorithm>
#include <omp.h>

namespace chebyshev {
namespace fft_kernels {

double jackson(int m, int M)
{
  return 1/(M+1.0) * ( (M-m+1.0) * cos( M_PI * m / (M + 1.0)) +
                       sin( M_PI * m / (M + 1.0)) / tan( M_PI / (M + 1.0)) );
}

std::vector<cplx> pre_factors(int M, int nump)
{
  std::vector<cplx> pf( M );
  for(int m = 0; m < M; m++)
    pf[m] = cplx( ( 2 - ( m == 0 ) ) * jackson(m, M) ) * std::polar( 1.0, M_PI * m / ( 2.0 * nump ) );
  return pf;
}


// Kubo-Bastin kernel (moved verbatim from Kubo_solver_FFT_kQuant::Bastin_FFTs).
void bastin(const std::vector<const cplx*>& L, const std::vector<const cplx*>& R,
            size_t size, int N, const std::vector<cplx>& pre_factors,
            fftw_plan& plan, int& plan_nump, cplx* r_data)
{
  const int M = int( L.size() );
  const int NB = 8;
  if( plan == nullptr || plan_nump != N ){
    if( plan ) fftw_destroy_plan( plan );
    fftw_complex *tin  = fftw_alloc_complex( size_t(NB) * N ),
                 *tout = fftw_alloc_complex( size_t(NB) * N );
    int n[1] = { N };
    plan = fftw_plan_many_dft( 1, n, NB,
                                       tin,  nullptr, 1, N,
                                       tout, nullptr, 1, N,
                                       FFTW_BACKWARD, FFTW_MEASURE | FFTW_PRESERVE_INPUT );
    fftw_free( tin );
    fftw_free( tout );
    plan_nump = N;
  }



#pragma omp parallel
  {
    // Per-thread workspace. Inputs beyond m >= M stay zero (zero padding).
    fftw_complex *in_raw  = fftw_alloc_complex( size_t(NB) * N ),
                 *out_raw = fftw_alloc_complex( size_t(NB) * N );
    cplx *in  = reinterpret_cast<cplx*>( in_raw  ),
         *out = reinterpret_cast<cplx*>( out_raw );
    std::fill( in, in + size_t(NB) * N, cplx(0.0) );

    cplx *in_RB  = in,         *in_IB  = in + 1*N, *in_RK  = in + 2*N, *in_IK  = in + 3*N,
         *in_DRB = in + 4*N,   *in_DIB = in + 5*N, *in_DRK = in + 6*N, *in_DIK = in + 7*N;
    const cplx *RB  = out,       *IB  = out + 1*N, *RK  = out + 2*N, *IK  = out + 3*N,
               *DRB = out + 4*N, *DIB = out + 5*N, *DRK = out + 6*N, *DIK = out + 7*N;

    // Dot-product partial results p(E), w(E), accumulated in real arithmetic.
    std::vector<double> p_re( N, 0.0 ), p_im( N, 0.0 ), w_re( N, 0.0 ), w_im( N, 0.0 );

#pragma omp for schedule(static)
    for(long l = 0; l < (long)size; l++){

      for(int m = 0; m < M; m++){
        const cplx pf  = pre_factors[m],
                   bra = L[m][l],
                   ket = R[m][l];
        const double dm = m;

        // complex * real scalars only: no __muldc3 calls.
        in_RB[m]  = pf * bra.real();
        in_IB[m]  = pf * bra.imag();
        in_RK[m]  = pf * ket.real();
        in_IK[m]  = pf * ket.imag();

        // The same inputs, multiplied by m, feed the derivative FFTs:
        in_DRB[m] = dm * in_RB[m];
        in_DIB[m] = dm * in_IB[m];
        in_DRK[m] = dm * in_RK[m];
        in_DIK[m] = dm * in_IK[m];
      }

      fftw_execute_dft( plan, in_raw, out_raw );

      // Same algebra as the previous std::complex version, in real arithmetic:
      //   p(k) += Re(G_bra) * G_ket  +  G_bra * Re(G_ket)
      //   w(k) += dG_bra * Re(G_ket) -  Re(G_bra) * dG_ket
      // with  LB  = Re(RB) - i Re(IB)   (Re(G) of the bra)
      //       RKr = Re(RK) + i Re(IK)   (Re(G) of the ket)
      // The conjugations on G and dG switch side between j < N/2 and j >= N/2.
      for(int j = 0; j < N; j++){
        const double rb_r = RB[j].real(), rb_i = RB[j].imag(),
                     ib_r = IB[j].real(), ib_i = IB[j].imag(),
                     rk_r = RK[j].real(), rk_i = RK[j].imag(),
                     ik_r = IK[j].real(), ik_i = IK[j].imag(),
                     drb_r = DRB[j].real(), drb_i = DRB[j].imag(),
                     dib_r = DIB[j].real(), dib_i = DIB[j].imag(),
                     drk_r = DRK[j].real(), drk_i = DRK[j].imag(),
                     dik_r = DIK[j].real(), dik_i = DIK[j].imag();

        const double lb_r = rb_r, lb_i = -ib_r;    // LB
        const double kr_r = rk_r, kr_i =  ik_r;    // RKr

        double gk_r, gk_i, gb_r, gb_i, dgb_r, dgb_i, dgk_r, dgk_i;
        if( j < N / 2 ){
          gk_r  = rk_r - ik_i;    gk_i  = rk_i + ik_r;      // RK + i IK
          gb_r  = rb_r - ib_i;    gb_i  = -rb_i - ib_r;     // conj(RB) - i conj(IB)
          dgb_r = drb_r - dib_i;  dgb_i = -drb_i - dib_r;   // conj(DRB) - i conj(DIB)
          dgk_r = drk_r - dik_i;  dgk_i = drk_i + dik_r;    // DRK + i DIK
        }
        else{
          gk_r  = rk_r + ik_i;    gk_i  = -rk_i + ik_r;     // conj(RK) + i conj(IK)
          gb_r  = rb_r + ib_i;    gb_i  = rb_i - ib_r;      // RB - i IB
          dgb_r = drb_r + dib_i;  dgb_i = drb_i - dib_r;    // DRB - i DIB
          dgk_r = drk_r + dik_i;  dgk_i = -drk_i + dik_r;   // conj(DRK) + i conj(DIK)
        }

        // p += LB*Gk + Gb*RKr
        p_re[j] += ( lb_r * gk_r - lb_i * gk_i ) + ( gb_r * kr_r - gb_i * kr_i );
        p_im[j] += ( lb_r * gk_i + lb_i * gk_r ) + ( gb_r * kr_i + gb_i * kr_r );

        // w += dGb*RKr - LB*dGk
        w_re[j] += ( dgb_r * kr_r - dgb_i * kr_i ) - ( lb_r * dgk_r - lb_i * dgk_i );
        w_im[j] += ( dgb_r * kr_i + dgb_i * kr_r ) - ( lb_r * dgk_i + lb_i * dgk_r );
      }
    }

# pragma omp critical
    {
      for(int k = 0; k < N; k++){
        r_data[ k ]     += cplx( p_re[k], p_im[k] );
        r_data[ k + N ] += cplx( w_re[k], w_im[k] );
      }
    }

    fftw_free( in_raw );
    fftw_free( out_raw );
  }
}


// Kubo-Greenwood kernel: r_data[k] += Re[ (sum_m c_m T_m(E_k) L_m)^* . (sum_m c_m T_m(E_k) R_m) ]
// summed over rows, same algebra as the original Greenwood_FFTs.
void greenwood(const std::vector<const cplx*>& L, const std::vector<const cplx*>& R,
               size_t size, int N, const std::vector<cplx>& pre_factors,
               fftw_plan& plan, int& plan_nump, cplx* r_data)
{
  const int M = int( L.size() );
  const int NB = 4;     // 0: re_bras 1: im_bras 2: re_kets 3: im_kets
  if( plan == nullptr || plan_nump != N ){
    if( plan ) fftw_destroy_plan( plan );
    fftw_complex *tin  = fftw_alloc_complex( size_t(NB) * N ),
                 *tout = fftw_alloc_complex( size_t(NB) * N );
    int n[1] = { N };
    plan = fftw_plan_many_dft( 1, n, NB, tin, nullptr, 1, N, tout, nullptr, 1, N,
                               FFTW_BACKWARD, FFTW_MEASURE | FFTW_PRESERVE_INPUT );
    fftw_free( tin ); fftw_free( tout );
    plan_nump = N;
  }

#pragma omp parallel
  {
    fftw_complex *in_raw  = fftw_alloc_complex( size_t(NB) * N ),
                 *out_raw = fftw_alloc_complex( size_t(NB) * N );
    cplx *in  = reinterpret_cast<cplx*>( in_raw ),
         *out = reinterpret_cast<cplx*>( out_raw );
    std::fill( in, in + size_t(NB) * N, cplx(0.0) );
    std::vector<double> acc( N, 0.0 );

#pragma omp for schedule(static)
    for(long l = 0; l < (long)size; l++){
      for(int m = 0; m < M; m++){
        const cplx pf = pre_factors[m], bra = L[m][l], ket = R[m][l];
        in[m]       = pf * bra.real();
        in[m + N]   = pf * bra.imag();
        in[m + 2*N] = pf * ket.real();
        in[m + 3*N] = pf * ket.imag();
      }
      fftw_execute_dft( plan, in_raw, out_raw );
      const cplx *RB = out, *IB = out + N, *RK = out + 2*N, *IK = out + 3*N;
      // Re[ (Re RB - i Re IB) (Re RK + i Re IK) ] = Re RB Re RK + Re IB Re IK
      for(int k = 0; k < N; k++)
        acc[k] += RB[k].real() * RK[k].real() + IB[k].real() * IK[k].real();
    }

#pragma omp critical
    {
      for(int k = 0; k < N; k++) r_data[k] += acc[k];
    }
    fftw_free( in_raw ); fftw_free( out_raw );
  }
}

}
}
