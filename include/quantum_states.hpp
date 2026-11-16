#ifndef QUANTUM_STATES
#define QUANTUM_STATES

#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <vector>
#include <complex>
#include <numeric>
#include <iostream>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
using namespace std; // for std::complex<double> , and std::vector





enum StateType
{
	LOCAL_STATE,
	USER_STATE,
	RANDOM_STATE,
	// Random phases over k-points on a single spin-orbital per call:
	// call number c fills orbital (c mod num_orbitals) of every k-block with
	// exp(i*phi_k)/sqrt(Nk) and leaves the rest zero (layout ik*num_orbitals + o).
	// Cycling through all orbitals makes the trace exact over orbitals and
	// stochastic only over k (exact for k-diagonal operators).
	ORBITAL_RANDOM_STATE
};

typedef std::complex<double>  Complex;
typedef std::vector<Complex>  Vector;

namespace qstates
{
	typedef std::complex<double> scalar;

	struct generator
	{
		public:

	  generator():count(0),dim(0),label("default"), num_states(100000000),kind(RANDOM_STATE),
	              num_orbitals(0), num_kpoints(0){ srand(3);}

		// Switch to ORBITAL_RANDOM_STATE. num_orbitals = spin-orbitals per k-block,
		// num_kpoints = number of k-blocks; their product must equal SystemSize().
		void SetOrbitalRandomStates(const int norb, const int nk)
		{
			if( norb <= 0 || nk <= 0 )
				throw std::invalid_argument("SetOrbitalRandomStates: orbitals and k-points must be positive");
			kind = ORBITAL_RANDOM_STATE;
			num_orbitals = norb;
			num_kpoints  = nk;
		}

		int NumberOfOrbitals() const { return num_orbitals; }
		int NumberOfKpoints()  const { return num_kpoints;  }

		int SystemSize() const
		{
			return dim;
		}

		int NumberOfStates() const
		{
			return num_states;
		}


		void NumberOfStates(const int n)
		{
			num_states = n;
			spos.reserve(n);
		}

		void SystemSize( const int n)
		{
			if( SystemSize() == 0 )
			{
				dim = n;
				out = std::vector< scalar >(dim);
				return ;
			}
			assert( SystemSize() == n);
			return ;
			
		}

		// Fills `out` with exp(i*phi_k)/sqrt(nk) on orbital `orb` of every k-block,
		// zero elsewhere. One rand() draw per k-point, in ascending k.
		void fillOrbitalRandomState(const size_t orb, const size_t norb, const size_t nk)
		{
			const size_t SUBDIM = norb * nk;
			if( out.size() != SUBDIM )
				throw std::runtime_error("orbital random state: system size " + std::to_string(out.size()) +
				                         " != orbitals x k-points = " + std::to_string(norb) + " x " + std::to_string(nk));
			std::fill(out.begin(), out.end(), 0.0);
			for( size_t ik = 0; ik < nk; ik++ ){
				double phase = 2.0*M_PI*(double)rand() / (double)RAND_MAX ;
				// same arithmetic as the original hack (bit-identical where it was correct)
				out[ ik * norb + orb ] = std::polar( 1.0, phase ) / sqrt(double(1.0/norb))/sqrt(double(SUBDIM));
			}
		}

		// LEGACY: the original Bismuthene hack, still used by Kubo_solver_FFT::compute
		// (inline_compute-Kubo-kpm-FFT*). Hard-codes 92 spin-orbitals x 6400 k-points and
		// picks orbital (r-1) mod 92 (r = 0 -> orbital 91, as before). Identical to the
		// old code for r <= 52; for r >= 53 the old size_t test (j-(r-1)) % 92 also hit
		// orbital r-53 of k-block 0 (a stray extra entry and rand() draw), which is fixed
		// here. Prefer SetOrbitalRandomStates() + getQuantumState().
	        bool getQuantumState(size_t r )
		{
		  const size_t norb = 92, nk = 6400;
		  fillOrbitalRandomState( (r + norb - 1) % norb, norb, nk );
		  return true;
		}
	  
		bool getQuantumState()
		{
			if( count < this->NumberOfStates() )
			{
				switch (kind)
				{
					case LOCAL_STATE:
						std::fill(out.begin(), out.end(), 0.0);
						out[ spos[count] ] = 1.0;
						break;
					case USER_STATE:
						std::cout<<"Using vector at"<<spos[count]<<std::endl;
						std::cout<<"With dimension: "<<count<<std::endl;
						out.assign(data.begin()+spos[count] , data.begin()+spos[count]+ out.size() ); 

						break;
						
						
					case RANDOM_STATE:
					{
						const double norm = sqrt(out.size());
						for( auto&x : out )
						{
							auto phi = 2.0*M_PI*(double)rand() / (double)RAND_MAX ;
							x = Complex(cos(phi)/norm,sin(phi)/norm );
						}
						break;
					}
					case ORBITAL_RANDOM_STATE:
						fillOrbitalRandomState( size_t(count) % size_t(num_orbitals),
						                        size_t(num_orbitals), size_t(num_kpoints) );
						break;
				}
				count++;
				return true;
			}
			return false;
		}
		
		std::string StateLabel()
		{return label;
		}
	
		
		std::vector< scalar >& State()
		{
			return out;
		}
		

		std::string label;
		int count;
		std::vector< scalar > out;
		std::vector< scalar > data;
		std::vector<int> spos;
		int dim;
		int num_states;
		StateType kind;
		int num_orbitals, num_kpoints;   // ORBITAL_RANDOM_STATE only
		
};
	
	inline 
	StateType String2State( std::string kind )
	{
		if( kind == "local" )
			return LOCAL_STATE;
		if( kind == "vector" )
			return USER_STATE;
		
		return RANDOM_STATE;
	}

	
	inline 
	void readLocalState(std::ifstream& file, generator& data)
	{
		int ibuff;
		file>>ibuff;
		data.NumberOfStates(ibuff);
		
		for ( int i = 0 ; i < data.num_states; i++ )
		{
			int ibuff;
			file>>ibuff;
			data.spos.push_back(ibuff);
		}
		assert( data.spos.size() == data.num_states  );	
		
		return ;
	};


	inline 
	void readCustomState(std::ifstream& file, generator& data)
	{
		int ibuff;
		file>>ibuff;
		std::cout<<"NumberOfStates"<<ibuff<<std::endl;
		data.NumberOfStates(ibuff);

		file>>ibuff;
		data.SystemSize(ibuff);
		
		const int size= data.SystemSize();
		const int num = data.NumberOfStates();
		data.data = std::vector< scalar >( size*num )  ;


		
		for ( int i = 0 ; i < num; i++ )
		{
			for ( int j = 0 ; j < size; j++ )
			{
				double re,im;
				file>>re>>im;
				data.data[i*size + j] = std::complex<double>(re,im);
				
			};
			data.spos.push_back(i*size);
			
		}
	
		return ;
	};
	
	
	inline 
	generator CreateStateSet(std::ifstream& file, std::string kind)
	{
		generator data;
		data.kind = String2State( kind );

		switch( data.kind)
		{
			case(LOCAL_STATE):
			readLocalState(file,data);
			break;
			case(USER_STATE):
			readCustomState(file,data);
			break;

			default:
			break;
			
		}
		

			
	return data;
	};



	inline 
	generator CreateLocalSet(std::vector<int> spos)
	{
		generator data;
		data.kind = LOCAL_STATE;

		data.NumberOfStates(spos.size());
		data.spos=spos;
		assert( data.spos.size() == data.num_states  );	
	return data;
	};


	
	inline
	generator LoadStateFile( string filename)
	{
		std::ifstream infile(filename);
    
		std::string kind("random_phase");
		if( infile.good() )
			infile>>kind;
		else
			std::cout<<"State file not found, using default"<<std::endl;

		std::cout<<"Building "<<kind<<" states"<<std::endl;
		auto states = CreateStateSet(infile,kind);
		std::cout<<"Success"<<std::endl;
		states.label=filename;
		return states;
	}

	inline
	int FillWithRandomPhase(Vector& X)
	{
		int kpm_seed = time(0); 	
		if( getenv("KPM_SEED") ) 
			kpm_seed = std::stoi(string(getenv("KPM_SEED")));
		srand( kpm_seed );
		std::cout<<"Current seed is "<<kpm_seed<<std::endl;
		const double norm = sqrt(X.size());
		int i = 0;
		for(auto& elem : X )
		{
			auto phi = 2.0*M_PI*(double)rand() / (double)RAND_MAX ;
			elem = Complex(cos(phi)/norm,sin(phi)/norm );
			if( i < 10 )
				std::cout<<elem.real()<<" "<<elem.imag()<<std::endl;
			i++;
			
		}


		return 0;	
	}
}
#endif
