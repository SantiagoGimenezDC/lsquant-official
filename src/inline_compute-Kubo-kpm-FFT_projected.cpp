// Fast-Chebyshev Kubo (Bastin / Greenwood) for the Graphene_KaneMele device with
// projected polynomials P T_n(H) P: the recursion runs with the full disordered
// Hamiltonian on the whole k-grid, and only the k-points near the Dirac points
// (device "range") are stored and traced over. See Kubo_solver_FFT_projected.hpp.

#include <iostream>
#include <string>
#include <map>
#include <cstdlib>
#include <cmath>
#include <omp.h>
#include <fftw3.h>

#include "Kubo_solver_FFT_projected.hpp"
#include "quantum_states.hpp"
#include "Device/Device.hpp"
#include "Device/Graphene_KaneMele.hpp"

static void printHelp()
{
  std::cout <<
    "Usage: inline_compute-Kubo-kpm-FFT_projected key=value ...\n"
    "  W=256            lattice size (W x W unit cells; the device needs W = LE)\n"
    "  M=1000           Chebyshev moments\n"
    "  R=10             random vectors\n"
    "  nump=0           energy points (default 10*M)\n"
    "  formula=bastin   bastin | greenwood\n"
    "  op1=5 op2=0      device vel_op directions: V1 applied to the random vector,\n"
    "                   V2 after the recursion (0 v_x, 1 v_y, 2-4 s_x,s_y,s_z, 5 s_z v_y)\n"
    "  range=0.1        kept k-points: |k - K_Dirac| < range*|b1|\n"
    "  KM=0 rashba=0 stgr=0 mz=0 HLD=0   Kane-Mele device couplings (eV)\n"
    "  dis=0            Anderson disorder width W (eV), uniform in [-W/2, W/2] per site\n"
    "  dis_seed=1000    disorder seed\n"
    "  rv_seed=3        random-vector seed\n"
    "  rv_type=random   random | orbital\n"
    "  label=KM         prefix of the output file\n";
}

int main(int argc, char* argv[])
{
  std::map<std::string, std::string> opt = {
    {"W","256"}, {"M","1000"}, {"R","10"}, {"nump","0"}, {"formula","bastin"},
    {"op1","5"}, {"op2","0"}, {"range","0.1"}, {"KM","0"}, {"rashba","0"}, {"stgr","0"},
    {"mz","0"}, {"HLD","0"}, {"dis","0"}, {"dis_seed","1000"}, {"rv_seed","3"},
    {"rv_type","random"}, {"label","KM"} };

  for( int i = 1; i < argc; i++ ){
    std::string s = argv[i];
    if( s == "-h" || s == "--help" ){ printHelp(); return 0; }
    size_t eq = s.find('=');
    if( eq == std::string::npos || !opt.count( s.substr(0, eq) ) ){
      std::cerr << "ERROR: unknown argument '" << s << "'\n"; printHelp(); return 1;
    }
    opt[ s.substr(0, eq) ] = s.substr(eq + 1);
  }
  if( opt["formula"] != "bastin" && opt["formula"] != "greenwood" ){
    std::cerr << "ERROR: formula must be bastin or greenwood\n"; return 1;
  }
  if( opt["rv_type"] != "random" && opt["rv_type"] != "orbital" ){
    std::cerr << "ERROR: rv_type must be random or orbital\n"; return 1;
  }

  const int W = std::stoi(opt["W"]), M = std::stoi(opt["M"]), R = std::stoi(opt["R"]);
  const int nump = std::stoi(opt["nump"]) > 0 ? std::stoi(opt["nump"]) : 10 * M;
  const double range = std::stod(opt["range"]), dis = std::stod(opt["dis"]);

  // The device plans multi-threaded FFTs in its constructor.
  fftw_init_threads();

  device_vars vars;
  vars.W_ = W; vars.LE_ = W; vars.C_ = 0;
  vars.dis_str_  = dis;
  vars.dis_seed_ = std::stoul(opt["dis_seed"]);
  vars.SUBDIM_ = size_t(W) * W;
  vars.DIM_    = size_t(W) * W;

  Graphene_KaneMele device( 1, range, std::stod(opt["stgr"]), std::stod(opt["mz"]),
                            std::stod(opt["rashba"]), std::stod(opt["KM"]), std::stod(opt["HLD"]), vars );

  // Anderson disorder on every site (2 per unit cell; both spin components of a
  // site share it). Device::Anderson_disorder() only fills SUBDIM_ entries,
  // which is the pruned size once the device is built.
  if( dis > 0.0 ){
    const size_t nsites = 2 * size_t(W) * W;
    r_type* V = device.dis();
    for( size_t i = 0; i < nsites; i++ )
      V[i] = dis * device.rng().get() - dis / 2.0;
  }

  chebyshev::Kubo_solver_FFT_projected::Params p;
  p.R = R; p.M = M; p.nump = nump;
  p.sym_formula = ( opt["formula"] == "bastin" ) ? chebyshev::KUBO_BASTIN : chebyshev::KUBO_GREENWOOD;
  p.op_ket = std::stoi(opt["op1"]);
  p.op_bra = std::stoi(opt["op2"]);
  p.area = device.sysLength() * device.sysLength();

  std::string name = opt["label"] + "_proj_" + opt["formula"] + "_op" + opt["op1"] + "-" + opt["op2"]
    + "_W" + opt["W"] + "_M" + opt["M"] + "_range" + opt["range"] + "_dis" + opt["dis"];
  if( dis > 0.0 && opt["dis_seed"] != "1000" ) name += "_disSeed" + opt["dis_seed"];
  if( opt["rv_seed"] != "3" )                   name += "_rvSeed" + opt["rv_seed"];
  if( opt["rv_type"] == "orbital" )             name += "_rvOrbital";
  p.outputfilename = name + ".conductivity";

  chebyshev::Kubo_solver_FFT_projected solver( device, p );

  // Spectral bounds: exact clean bounds widened by the disorder (Weyl), +1% margin.
  std::array<double,2> cb = solver.clean_bounds();
  const double lo = cb[0] - dis / 2.0, hi = cb[1] + dis / 2.0;
  p.a = 0.5 * ( hi - lo ) * 1.01;
  p.b = 0.5 * ( hi + lo );
  device.adimensionalize( p.a, p.b );
  solver.set_scaling( p.a, p.b );
  std::cout << "Spectrum: clean [" << cb[0] << ", " << cb[1] << "] eV, with disorder ["
            << lo << ", " << hi << "] eV  ->  a = " << p.a << ", b = " << p.b << std::endl;
  std::cout << "Area: " << p.area << " nm^2,  output: " << p.outputfilename << std::endl;

  qstates::generator gen;
  std::srand( std::stoul(opt["rv_seed"]) );
  if( opt["rv_type"] == "orbital" ){
    const int nk = int( solver.pruned_size() / 4 );
    gen.SetOrbitalRandomStates( 4, nk );
    if( R % 4 != 0 )
      std::cout << "WARNING: R = " << R << " is not a multiple of 4 (orbitals per k-point)" << std::endl;
  }

  solver.compute( gen );
  std::cout << "End of program" << std::endl;
  return 0;
}
