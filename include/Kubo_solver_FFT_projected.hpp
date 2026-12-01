#ifndef KUBO_SOLVER_FFT_PROJECTED_HPP
#define KUBO_SOLVER_FFT_PROJECTED_HPP

// Fast-Chebyshev Kubo solver with projected Chebyshev polynomials
// (Graphene_KaneMele device only).
//
// The pruned k-space device stores and applies P H P, where P projects onto
// the k-points near the Dirac points (Graphene_KaneMele::kList()). Iterating
// P H P drops every scattering path that leaves the pruned set K, because
// T_n(P H P) != P T_n(H) P.
//
// This solver instead runs the Chebyshev recursion for the FULL Hamiltonian
// on full-grid vectors (all W x LE k-points):
//   - clean part: the device's own 4x4 Bloch blocks Hk_single(k) on every k,
//   - disorder:   on-site Anderson potential applied in real space through the
//                 device's full-grid FFTs (to_kSpace(.., .., +1 / -1)),
// and stores only P T_n(H) P: the K components of each T_n(H)|phi>, with the
// random vectors |phi> drawn on K. The stored vectors are then fed to the same
// Bastin / Greenwood FFT kernels as the other solvers:
//   mu_mn = Tr_K[ V1 P T_m(H) P V2 P T_n(H) P ]     (V1, V2 k-diagonal)
// so the trace is restricted to K while every T_n(H) keeps all the scattering
// through the rest of the Brillouin zone.
//
// Cost per Chebyshev step: one block-diagonal pass over all W*LE k-points plus
// 8 FFTs of size W x LE (same FFT count as the pruned device); memory for the
// stored polynomials is only 2 * M * SUBDIM.

#include <string>
#include <vector>
#include <complex>
#include <array>
#include <fftw3.h>
#include <eigen3/Eigen/Dense>

#include "Kubo_solver_FFT.hpp"     // chebyshev::formula
#include "quantum_states.hpp"

class Graphene_KaneMele;

namespace chebyshev
{

class Kubo_solver_FFT_projected
{
  public:
    typedef std::complex<double> cplx;

    struct Params {
      int R = 1;                     // random vectors
      int M = 100;                   // Chebyshev moments
      int nump = 1000;               // energy points (FFT length)
      formula sym_formula = KUBO_BASTIN;
      int op_ket = 5;                // device->vel_op dir applied to |phi> (V1)
      int op_bra = 0;                // device->vel_op dir applied after the recursion (V2)
      double a = 1.0, b = 0.0;       // H~ = (H - b)/a
      double area = 1.0;             // system area (nm^2), for the normalization
      std::string outputfilename = "out";
    };

    Kubo_solver_FFT_projected(Graphene_KaneMele& device, const Params& params);
    ~Kubo_solver_FFT_projected();

    void compute(qstates::generator& gen);

    // Exact clean spectral bounds (min, max eigenvalue over the full k-grid).
    std::array<double,2> clean_bounds() const;

    // ---- building blocks (public for testing) ----
    // y = H~ x on full-grid k vectors (size 4*W*LE, block (j*W + i) = k-point (i, j))
    void apply_H(cplx* y, const cplx* x);
    // Chebyshev chain of P T_n(H) P: start from a pruned vector (size SUBDIM)
    // and store the pruned (K) part of T_n(H)|start>, n = 0..M-1.
    void projected_chain(const cplx* start, std::vector<std::vector<cplx>>& store);

    size_t full_size()   const { return NF_; }
    size_t pruned_size() const { return SUB_; }
    const Params& params() const { return p_; }
    void set_scaling(double a, double b) { p_.a = a; p_.b = b; }

  private:
    Graphene_KaneMele& dev_;
    Params p_;
    size_t W_, LE_, NF_, NK_, SUB_;
    bool disordered_ = false;

    std::vector<Eigen::Matrix4cd> Hk_;   // Bloch blocks on the full grid
    std::vector<size_t> sub2full_;       // pruned k index -> full-grid block
    std::vector<cplx> T0_, T1_, T2_, rbuf_, kbuf_;

    fftw_plan kernel_plan_ = nullptr;
    int kernel_plan_nump_ = 0;

    void embed  (cplx* full, const cplx* sub);    // zero outside K
    void extract(cplx* sub,  const cplx* full);
};


// Post-processing of the projected solver: same formulas and file layout as
// the kQuant post-processing, with an explicit normalization.
//   Greenwood: sigma(E) = 2 * D / (a^2 * Omega) * Re[r] / (1 - x^2)
//   Bastin:    integrand(x) = 2 * D / (a^2 * Omega) * [x Re p - sqrt(1-x^2) Im w] / (1-x^2)^2,
//              sigma(E) = int_{-1}^{x(E)} integrand dx
// with D = SUBDIM (random vectors normalized on K), Omega the area. With
// velocities in eV*nm (device vel_op) and Omega in nm^2 this is sigma in e^2/h.
class Kubo_solver_FFT_postProcess_projected
{
  public:
    typedef std::complex<double> value_t;
    typedef double r_value_t;

    Kubo_solver_FFT_postProcess_projected(int nump, double a, double b, double D, double area,
                                          formula f, const std::string& filename);
    void operator()(const value_t* final_data, const value_t* r_data, int r);

  private:
    int nump_;
    double a_, b_, D_, area_;
    formula f_;
    std::string filename_;
    std::vector<r_value_t> E_points_;

    void rearrange_crescent_order(r_value_t* v) const;
    void integration_linqt(const r_value_t* E, const r_value_t* integrand, r_value_t* out) const;
    void Bastin_postProcess(const value_t* final_data, const value_t* r_data, int r);
    void Greenwood_postProcess(const value_t* final_data, const value_t* r_data, int r);
};

}

#endif
