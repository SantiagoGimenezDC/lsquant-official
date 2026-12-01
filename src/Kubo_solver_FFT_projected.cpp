#include "Kubo_solver_FFT_projected.hpp"
#include "kubo_fft_kernels.hpp"
#include "Device/Graphene_KaneMele.hpp"
#include "time_station.hpp"

#include <eigen3/Eigen/Eigenvalues>
#include <sys/stat.h>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <omp.h>

namespace chebyshev
{

typedef Kubo_solver_FFT_projected::cplx cplx;


Kubo_solver_FFT_projected::Kubo_solver_FFT_projected(Graphene_KaneMele& device, const Params& params)
  : dev_(device), p_(params)
{
  W_  = dev_.parameters().W_;
  LE_ = dev_.parameters().LE_;
  NF_ = 4 * W_ * LE_;
  NK_ = dev_.kList().size();
  SUB_ = 4 * NK_;
  disordered_ = ( dev_.parameters().dis_str_ != 0.0 );

  if( !dev_.isKspace() )
    throw std::runtime_error("Kubo_solver_FFT_projected: the device must be built in k-space mode");

  // Bloch blocks on the full grid, identical to the pruned device's H_k_cut_.
  Hk_.resize( W_ * LE_ );
#pragma omp parallel for collapse(2)
  for( size_t j = 0; j < LE_; j++ )
    for( size_t i = 0; i < W_; i++ )
      Hk_[ j * W_ + i ] = dev_.Hk_single( Eigen::Vector2d( double(i), double(j) ) );

  sub2full_.resize( NK_ );
  for( size_t ks = 0; ks < NK_; ks++ ){
    const Eigen::Vector2d& k = dev_.kList()[ks];
    sub2full_[ks] = size_t(k(1)) * W_ + size_t(k(0));
  }

  T0_.assign( NF_, 0.0 ); T1_.assign( NF_, 0.0 ); T2_.assign( NF_, 0.0 );
  if( disordered_ ){ rbuf_.assign( NF_, 0.0 ); kbuf_.assign( NF_, 0.0 ); }

  std::cout << "Projected Kubo solver: full grid " << W_ << " x " << LE_ << " (" << NF_
            << " states), kept k-points " << NK_ << " (SUBDIM " << SUB_ << ")" << std::endl;
}


Kubo_solver_FFT_projected::~Kubo_solver_FFT_projected()
{
  if( kernel_plan_ ) fftw_destroy_plan( kernel_plan_ );
}


std::array<double,2> Kubo_solver_FFT_projected::clean_bounds() const
{
  double lo = 1e300, hi = -1e300;
#pragma omp parallel for reduction(min:lo) reduction(max:hi)
  for( size_t blk = 0; blk < Hk_.size(); blk++ ){
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix4cd> es( Hk_[blk], Eigen::EigenvaluesOnly );
    lo = std::min( lo, es.eigenvalues()(0) );
    hi = std::max( hi, es.eigenvalues()(3) );
  }
  return { lo, hi };
}


void Kubo_solver_FFT_projected::embed(cplx* full, const cplx* sub)
{
#pragma omp parallel for
  for( size_t i = 0; i < NF_; i++ ) full[i] = 0.0;
#pragma omp parallel for
  for( size_t ks = 0; ks < NK_; ks++ )
    for( int c = 0; c < 4; c++ )
      full[ sub2full_[ks] * 4 + c ] = sub[ ks * 4 + c ];
}


void Kubo_solver_FFT_projected::extract(cplx* sub, const cplx* full)
{
#pragma omp parallel for
  for( size_t ks = 0; ks < NK_; ks++ )
    for( int c = 0; c < 4; c++ )
      sub[ ks * 4 + c ] = full[ sub2full_[ks] * 4 + c ];
}


void Kubo_solver_FFT_projected::apply_H(cplx* y, const cplx* x)
{
  const double a = p_.a, b = p_.b;

  // Clean part: block diagonal in k.
#pragma omp parallel for
  for( size_t blk = 0; blk < Hk_.size(); blk++ ){
    Eigen::Map<const Eigen::Vector4cd> xb( x + 4 * blk );
    Eigen::Map<Eigen::Vector4cd>       yb( y + 4 * blk );
    yb = ( Hk_[blk] * xb - b * xb ) / a;
  }

  // Disorder: diagonal in real space, one potential per site (both spins),
  // components (2i, 2i+1) <-> site i, exactly as in Graphene_KaneMele.
  if( disordered_ ){
    dev_.to_kSpace( rbuf_.data(), x, 1 );            // k -> r  (full grid)
    const r_type* V = dev_.dis();
#pragma omp parallel for
    for( size_t i = 0; i < NF_ / 2; i++ ){
      rbuf_[2*i]   *= V[i] / a;
      rbuf_[2*i+1] *= V[i] / a;
    }
    dev_.to_kSpace( kbuf_.data(), rbuf_.data(), -1 ); // r -> k  (full grid)
#pragma omp parallel for
    for( size_t i = 0; i < NF_; i++ ) y[i] += kbuf_[i];
  }
}


void Kubo_solver_FFT_projected::projected_chain(const cplx* start, std::vector<std::vector<cplx>>& store)
{
  const int M = int( store.size() );
  cplx *t0 = T0_.data(), *t1 = T1_.data(), *t2 = T2_.data();

  embed( t0, start );
  extract( store[0].data(), t0 );
  if( M == 1 ) return;

  apply_H( t1, t0 );
  extract( store[1].data(), t1 );

  for( int m = 2; m < M; m++ ){
    apply_H( t2, t1 );
#pragma omp parallel for
    for( size_t i = 0; i < NF_; i++ ) t2[i] = 2.0 * t2[i] - t0[i];
    extract( store[m].data(), t2 );
    std::swap( t0, t1 );
    std::swap( t1, t2 );
  }
}


void Kubo_solver_FFT_projected::compute(qstates::generator& gen)
{
  time_station solver_station;
  mkdir( "vecs", 0755 );

  const int M = p_.M, N = p_.nump;
  std::vector<std::vector<cplx>> L( M, std::vector<cplx>( SUB_ ) ), R( M, std::vector<cplx>( SUB_ ) );
  std::vector<cplx> tmp( SUB_ ), r_data( 2 * N, 0.0 ), final_data( 2 * N, 0.0 );
  const std::vector<cplx> pre = fft_kernels::pre_factors( M, N );

  std::vector<const cplx*> Lp( M ), Rp( M );
  for( int m = 0; m < M; m++ ){ Lp[m] = L[m].data(); Rp[m] = R[m].data(); }

  Kubo_solver_FFT_postProcess_projected post( N, p_.a, p_.b, double(SUB_), p_.area,
                                              p_.sym_formula, p_.outputfilename );

  std::cout << "Memory for the stored polynomials: "
            << 2.0 * M * SUB_ * sizeof(cplx) / 1e9 << " GB; full-grid work vectors: "
            << ( disordered_ ? 5.0 : 3.0 ) * NF_ * sizeof(cplx) / 1e9 << " GB" << std::endl;

  for( int r = 0; r < p_.R; r++ ){
    time_station rv_time;
    std::cout << std::endl << "Computing: " << r + 1 << "/" << p_.R << std::endl;

    gen.SystemSize( int(SUB_) );
    gen.getQuantumState();
    std::vector<cplx>& phi = gen.State();

    time_station chain_time;
    // Kets: P T_m(H) P V1 |phi>
    dev_.vel_op( tmp.data(), phi.data(), p_.op_ket );
    projected_chain( tmp.data(), L );
    // Bras: V2 P T_n(H) P |phi>   (V2 is k-diagonal, so it commutes with P)
    projected_chain( phi.data(), R );
    for( int m = 0; m < M; m++ ){
      dev_.vel_op( tmp.data(), R[m].data(), p_.op_bra );
      R[m].swap( tmp );
      Rp[m] = R[m].data();
    }
    chain_time.stop( "       Chebyshev chains time:      " );

    time_station fft_time;
    if( p_.sym_formula == KUBO_BASTIN )
      fft_kernels::bastin( Lp, Rp, SUB_, N, pre, kernel_plan_, kernel_plan_nump_, r_data.data() );
    else
      fft_kernels::greenwood( Lp, Rp, SUB_, N, pre, kernel_plan_, kernel_plan_nump_, r_data.data() );
    fft_time.stop( "       FFT operations time:        " );

    for( int i = 0; i < 2 * N; i++ )
      final_data[i] = ( final_data[i] * double(r) + r_data[i] ) / double(r + 1);
    post( final_data.data(), r_data.data(), r + 1 );
    std::fill( r_data.begin(), r_data.end(), cplx(0.0) );

    rv_time.stop( "       Total RandVec time:         " );
  }
  solver_station.stop( "Total case execution time:              " );
}




// ───────────────────────── post-processing ─────────────────────────

Kubo_solver_FFT_postProcess_projected::Kubo_solver_FFT_postProcess_projected(
    int nump, double a, double b, double D, double area, formula f, const std::string& filename)
  : nump_(nump), a_(a), b_(b), D_(D), area_(area), f_(f), filename_(filename), E_points_(nump)
{
  for( int k = 0; k < nump_; k++ )
    E_points_[k] = cos( M_PI * ( 2 * k + 0.5 ) / nump_ );
}


void Kubo_solver_FFT_postProcess_projected::operator()(const value_t* final_data, const value_t* r_data, int r)
{
  if( f_ == KUBO_GREENWOOD ) Greenwood_postProcess( final_data, r_data, r );
  if( f_ == KUBO_BASTIN )    Bastin_postProcess( final_data, r_data, r );
}


// Same reordering as the other post-processing classes (FFT grid -> ascending E).
void Kubo_solver_FFT_postProcess_projected::rearrange_crescent_order(r_value_t* v) const
{
  std::vector<r_value_t> original( v, v + nump_ );
  for( int k = 0; k < nump_ / 2; k++ ){
    v[ 2 * k ]     = original[ k ];
    v[ 2 * k + 1 ] = original[ nump_ - k - 1 ];
  }
  for( int k = 0; k < nump_ / 2; k++ )
    std::swap( v[k], v[ nump_ - k - 1 ] );
}


void Kubo_solver_FFT_postProcess_projected::integration_linqt(const r_value_t* E, const r_value_t* integrand, r_value_t* out) const
{
  double acc = 0;
  for( int i = 0; i < nump_ - 1; i++ ){
    acc += integrand[i] * ( E[i+1] - E[i] );
    out[i] = acc;
  }
}


void Kubo_solver_FFT_postProcess_projected::Bastin_postProcess(const value_t* final_data, const value_t* r_data, int r)
{
  const int N = nump_;
  const double prefactor = 2.0 * D_ / ( a_ * a_ * area_ );

  std::vector<r_value_t> E( E_points_ ), integ( N, 0.0 ), rv_integ( N, 0.0 ), sigma( N, 0.0 ), rv_sigma( N, 0.0 );
  rearrange_crescent_order( E.data() );

  for( int k = 0; k < N; k++ ){
    const double x = E_points_[k], s = sqrt( 1.0 - x * x ), den = pow( 1.0 - x * x, 2.0 );
    integ[k]    = prefactor * ( x * real( final_data[k] ) - s * imag( final_data[k + N] ) ) / den;
    rv_integ[k] = prefactor * ( x * real( r_data[k] )     - s * imag( r_data[k + N] ) )     / den;
  }
  rearrange_crescent_order( integ.data() );
  rearrange_crescent_order( rv_integ.data() );

  integration_linqt( E.data(), integ.data(), sigma.data() );
  integration_linqt( E.data(), rv_integ.data(), rv_sigma.data() );

  std::ofstream dataR( "vecs/r" + std::to_string(r) + "_" + filename_ );
  for( int e = 0; e < N; e++ ) dataR << a_ * E[e] + b_ << "  " << rv_sigma[e] << "  " << sigma[e] << "\n";

  std::ofstream dataP( filename_ );
  for( int e = 0; e < N; e++ ) dataP << a_ * E[e] + b_ << "  " << sigma[e] << "\n";

  std::ofstream dataI( filename_ + "_integrand" );
  for( int e = 0; e < N; e++ ) dataI << a_ * E[e] + b_ << "  " << integ[e] << "\n";
}


void Kubo_solver_FFT_postProcess_projected::Greenwood_postProcess(const value_t* final_data, const value_t* r_data, int r)
{
  const int N = nump_;
  const double omega = D_ / ( a_ * a_ * area_ );

  std::vector<r_value_t> E( E_points_ ), sigma( N ), rv_sigma( N );
  rearrange_crescent_order( E.data() );
  for( int k = 0; k < N; k++ ){
    const double den = 1.0 - E_points_[k] * E_points_[k];
    sigma[k]    = 2.0 * omega * real( final_data[k] ) / den;
    rv_sigma[k] = 2.0 * omega * real( r_data[k] )     / den;
  }
  rearrange_crescent_order( sigma.data() );
  rearrange_crescent_order( rv_sigma.data() );

  std::ofstream dataR( "vecs/r" + std::to_string(r) + "_" + filename_ );
  for( int e = 0; e < N; e++ ) dataR << a_ * E[e] + b_ << "  " << rv_sigma[e] << "  " << sigma[e] << "\n";

  std::ofstream dataP( filename_ );
  for( int e = 0; e < N; e++ ) dataP << a_ * E[e] + b_ << "  " << sigma[e] << "\n";
}

}
