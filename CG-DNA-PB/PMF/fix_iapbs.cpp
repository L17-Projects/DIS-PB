// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
#include "utils.h"

#include "fix_iapbs.h"
#include <string>
#include <cstdio>
#include <mpi.h>

#include "atom.h"
//#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "input.h"
#include "memory.h"
#include "modify.h"
#include "pair.h"
#include "region.h"
#include "respa.h"
#include "update.h"
#include "variable.h"
#include <algorithm>

#include <iostream>
using namespace std;
#include <cstring>
#include <math.h>
#include <stdlib.h> 
#include<fstream>
#include<istream>
#include<vector>
#include<sstream>
#include <typeinfo>
#include <assert.h> 
#include <iomanip>
#include <numeric>
#include <unordered_map>
#include <cmath>
#include <cstdio>


// ---- minimal iAPBS interface: declare apbsdrv_ only ----
extern "C" {

// iAPBS uses up to 10 ion species in its headers (MAXION=10 in generic/vhal.h)
// We only need this for our local array sizes.
#ifndef MAXION
#define MAXION 10
#endif

// We only use these arrays as scratch; size just needs to be >= number of calcs.
// Make it safely large.
#ifndef NOSH_MAXCALC
#define NOSH_MAXCALC 100
#endif

    
char *setupString(double r_param[9], int i_param[28], double grid[3],
                  int dime[3], double ionq[MAXION], double ionc[MAXION],
                  double ionr[MAXION], double glen[3], double center[3],
                  double cglen[3], double fglen[3],
                  double ccenter[3], double fcenter[3], double *ofrac,
                  int pdime[3], int debug);

int apbsdrv_(
    int *nat,
    double *x,
    double *y,
    double *z,
    double *radius,
    double *charge,
    double r_param[9],
    int i_param[28],
    double grid[3],
    int dime[3],
    int pdime[3],
    double glen[3],
    double center[3],
    double cglen[3],
    double fglen[3],
    double ccenter[3],
    double fcenter[3],
    double *ofrac,
    int *dbg,
    double ionq[MAXION],
    double ionc[MAXION],
    double ionr[MAXION],
    double esEnergy[NOSH_MAXCALC],
    double npEnergy[NOSH_MAXCALC],
    double *apbsdx,
    double *apbsdy,
    double *apbsdz,
    double *apbsqfx,
    double *apbsqfy,
    double *apbsqfz,
    double *apbsibx,
    double *apbsiby,
    double *apbsibz,
    double *apbsnpx,
    double *apbsnpy,
    double *apbsnpz,
    double *apbsdbx,
    double *apbsdby,
    double *apbsdbz,
    double apbsgrid_meta[13],
    double **apbsgrid
);

} // extern "C"

// -----------------------------------------------------------------------------
// MD-derived dielectric profile storage
// File format expected:
//   # r_A epsilon
//   0.0  2.0
//   2.0  5.5
//   ...
//
// Units:
//   r in Angstrom
//   epsilon unitless
// -----------------------------------------------------------------------------

static std::vector<double> iapbs_eps_r_;
static std::vector<double> iapbs_eps_val_;
static bool iapbs_eps_profile_loaded_ = false;


static double iapbs_eps_profile_test_(double r_ang)
{
  const double eps_core = 2.0;
  const double eps_bulk = 78.4;
  const double r0 = 10.0;
  const double lambda = 8.0;

  if (r_ang <= r0) return eps_core;

  double eps = eps_core + (eps_bulk - eps_core) *
               (1.0 - std::exp(-(r_ang - r0) / lambda));

  if (eps < eps_core) eps = eps_core;
  if (eps > eps_bulk) eps = eps_bulk;

  return eps;
}


static void iapbs_load_eps_profile_(const char *fname) //poklciana potem v post force ko klcie use diel
{
  if (iapbs_eps_profile_loaded_) return;

  std::ifstream fin(fname);

  if (!fin.is_open()) {
    std::fprintf(stderr,
      "[iapbs-eps] WARNING: could not open epsilon profile file '%s'. "
      "Falling back to test profile.\n",
      fname);
    iapbs_eps_profile_loaded_ = true;
    return;
  }

  std::string line;
  int nread = 0;

  while (std::getline(fin, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') continue;

    std::istringstream iss(line);
    double r = 0.0;
    double eps = 0.0;

    if (!(iss >> r >> eps)) continue;

    if (eps < 1.0) eps = 1.0;
    if (eps > 200.0) eps = 200.0;

    iapbs_eps_r_.push_back(r);
    iapbs_eps_val_.push_back(eps);
    nread++;
  }

  fin.close();

  if (nread < 2) {
    std::fprintf(stderr,
      "[iapbs-eps] WARNING: epsilon profile file '%s' has fewer than 2 valid rows. "
      "Falling back to test profile.\n",
      fname);

    iapbs_eps_r_.clear();
    iapbs_eps_val_.clear();
  } else {
    // Sort by radius, just in case the file is not sorted.
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(iapbs_eps_r_.size());

    for (size_t i = 0; i < iapbs_eps_r_.size(); i++) {
      pairs.push_back(std::make_pair(iapbs_eps_r_[i], iapbs_eps_val_[i]));
    }

    std::sort(pairs.begin(), pairs.end());

    for (size_t i = 0; i < pairs.size(); i++) {
      iapbs_eps_r_[i] = pairs[i].first;
      iapbs_eps_val_[i] = pairs[i].second;
    }

    std::fprintf(stderr,
      "[iapbs-eps] loaded %d epsilon profile points from '%s'\n"
      "[iapbs-eps] r_min=%g eps_min=%g  r_max=%g eps_max=%g\n",
      nread,
      fname,
      iapbs_eps_r_.front(),
      iapbs_eps_val_.front(),
      iapbs_eps_r_.back(),
      iapbs_eps_val_.back());
  }

  iapbs_eps_profile_loaded_ = true;
}

static double iapbs_eps_profile_from_file_(double r_ang)
{
  // If file was not loaded or failed, use fallback test profile.
  if (iapbs_eps_r_.size() < 2) {
    return iapbs_eps_profile_test_(r_ang);
  }

  // Below first tabulated point: use first value.
  if (r_ang <= iapbs_eps_r_.front()) {
    return iapbs_eps_val_.front();
  }

  // Above last tabulated point: use last value, usually bulk epsilon.
  if (r_ang >= iapbs_eps_r_.back()) {
    return iapbs_eps_val_.back();
  }

  // Find interval [r_i, r_{i+1}]
  auto it = std::upper_bound(iapbs_eps_r_.begin(), iapbs_eps_r_.end(), r_ang);
  size_t hi = static_cast<size_t>(it - iapbs_eps_r_.begin());
  size_t lo = hi - 1;

  const double r0 = iapbs_eps_r_[lo];
  const double r1 = iapbs_eps_r_[hi];
  const double e0 = iapbs_eps_val_[lo];
  const double e1 = iapbs_eps_val_[hi];

  const double t = (r_ang - r0) / (r1 - r0); //r_ang is grid point distnace to DNA, r0 and r1 are the two tabulated distances from e(r) all-atom, e0 and e1 are the corresponding epsilons. t is the fractional distance of r_ang between r0 and r1.

  double eps = e0 + t * (e1 - e0);

  if (eps < 1.0) eps = 1.0;
  if (eps > 200.0) eps = 200.0;

  return eps;
}




static double iapbs_softmin2_(double r1, double r2, double lambda)
{
  const double a = std::exp(-r1 / lambda);
  const double b = std::exp(-r2 / lambda);

  return -lambda * std::log(a + b);
}


static double iapbs_eps_two_dna_xy_(double map_x, double map_y,
                                    double dna1_x, double dna1_y,
                                    double dna2_x, double dna2_y)
{
  const double d1x = map_x - dna1_x;
  const double d1y = map_y - dna1_y;
  const double d2x = map_x - dna2_x;
  const double d2y = map_y - dna2_y;

  const double r1 = std::sqrt(d1x*d1x + d1y*d1y);
  const double r2 = std::sqrt(d2x*d2x + d2y*d2y);

  const double reff = iapbs_softmin2_(r1, r2, 2.0);
  //return 78.4;
  return iapbs_eps_profile_from_file_(reff);
  //return iapbs_eps_profile_test_(reff);
}


static void iapbs_write_dx_scalar_(const char *fname,
                                   int map_dimx, int map_dimy, int map_dimz,
                                   double map_ox, double map_oy, double map_oz,
                                   double map_dx, double map_dy, double map_dz,
                                   const std::vector<double> &map_values)
{
  FILE *fp = std::fopen(fname, "w");
  if (!fp) return;

  std::fprintf(fp, "object 1 class gridpositions counts %d %d %d\n",
               map_dimx, map_dimy, map_dimz);

  std::fprintf(fp, "origin %.10g %.10g %.10g\n",
               map_ox, map_oy, map_oz);

  std::fprintf(fp, "delta %.10g 0 0\n", map_dx);
  std::fprintf(fp, "delta 0 %.10g 0\n", map_dy);
  std::fprintf(fp, "delta 0 0 %.10g\n", map_dz);

  std::fprintf(fp, "object 2 class gridconnections counts %d %d %d\n",
               map_dimx, map_dimy, map_dimz);

  const int map_total = map_dimx * map_dimy * map_dimz;

  std::fprintf(fp,
               "object 3 class array type double rank 0 items %d data follows\n",
               map_total);

  int map_col = 0;

  for (int map_idx = 0; map_idx < map_total; map_idx++) {
    std::fprintf(fp, " %.8e", map_values[map_idx]);
    map_col++;

    if (map_col == 3) {
      std::fprintf(fp, "\n");
      map_col = 0;
    }
  }

  if (map_col != 0) std::fprintf(fp, "\n");

  std::fprintf(fp, "attribute \"dep\" string \"positions\"\n");
  std::fprintf(fp, "object \"regular positions regular connections\" class field\n");
  std::fprintf(fp, "component \"positions\" value 1\n");
  std::fprintf(fp, "component \"connections\" value 2\n");
  std::fprintf(fp, "component \"data\" value 3\n");

  std::fclose(fp);
}

using namespace LAMMPS_NS;
using namespace FixConst;

//enum{NONE,CONSTANT,EQUAL,ATOM};

/* ---------------------------------------------------------------------- */

FixIapbs::FixIapbs(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  // fix ID GROUP iapbs <73 values>
  // arg[0]=fix  arg[1]=ID  arg[2]=GROUP  arg[3]=iapbs
  const int FIRST = 5;
  const int NVALUES = 73;
  const int MINARG = FIRST + NVALUES;

  if (narg < MINARG)
    error->all(FLERR, "Illegal fix iapbs command: not enough arguments");
  
  nevery = utils::inumeric(FLERR, arg[4], false, lmp);
  if (nevery <= 0) error->all(FLERR, "fix iapbs: nevery must be > 0");

  int idx = FIRST;   // start reading pb_pdie at arg[5]

  dynamic_group_allow = 1;
  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 3;
  global_freq = 1;
  extscalar = 1;
  extvector = 1;
  energy_global_flag = 1;
  virial_global_flag = virial_peratom_flag = 1;
  respa_level_support = 1;
  ilevel_respa = 0;


  auto getd = [&](const char *name) -> double {
    if (idx >= narg) error->all(FLERR, (std::string("fix iapbs missing arg: ") + name).c_str());
    return utils::numeric(FLERR, arg[idx++], false, lmp);
  };

  auto geti = [&](const char *name) -> int {
    if (idx >= narg) error->all(FLERR, (std::string("fix iapbs missing arg: ") + name).c_str());
    return utils::inumeric(FLERR, arg[idx++], false, lmp);
  };

  // -------------------------
  // r_param[0..8] (9 reals)
  // -------------------------
  r_param[0] = getd("pdie");
  r_param[1] = getd("sdie");
  r_param[2] = getd("srad");
  r_param[3] = getd("swin");
  r_param[4] = getd("temp");
  r_param[5] = getd("sdens");
  r_param[6] = getd("gamma");
  r_param[7] = getd("smpbe_vol");
  r_param[8] = getd("smpbe_size");

  // -------------------------
  // i_param[0..27] (28 ints)
  // -------------------------
  i_param[0]  = geti("sim_type");
  i_param[1]  = geti("nlev");
  i_param[2]  = geti("grid_centering_mode");
  i_param[3]  = geti("coarse_centering_mode");
  i_param[4]  = geti("fine_centering_mode");
  i_param[5]  = geti("chgm");
  i_param[6]  = geti("pbe_mode");
  i_param[7]  = geti("bcfl");
  i_param[8]  = geti("srfm");
  i_param[9]  = geti("calcforce");
  i_param[10] = geti("calcenergy");
  i_param[11] = geti("write_pot");
  i_param[12] = geti("write_charge");
  i_param[13] = geti("write_smol");
  i_param[14] = geti("write_kappa");
  i_param[15] = geti("write_diel");
  i_param[16] = geti("write_atompot");
  i_param[17] = geti("use_pot");
  i_param[18] = geti("not_used");
  i_param[19] = geti("apol_calcforce");
  i_param[20] = geti("apol_calcenergy");
  i_param[21] = geti("nIons");
  i_param[22] = geti("use_charge");
  i_param[23] = geti("use_kappa");
  i_param[24] = geti("use_diel");
  i_param[25] = geti("write_gradx");
  i_param[26] = geti("write_grady");
  i_param[27] = geti("write_gradz");

  // -------------------------
  // grid spacing (3 reals)
  // -------------------------
  
  grid[0] = getd("gridx");
  grid[1] = getd("gridy");
  grid[2] = getd("gridz");

  // dime / pdime (3 ints + 3 ints)
  dime[0] = geti("dimex");
  dime[1] = geti("dimey");
  dime[2] = geti("dimez");

  pdime[0] = geti("pdimex");
  pdime[1] = geti("pdimey");
  pdime[2] = geti("pdimez");

  // glen (3 reals)
  glen[0] = getd("glenx");
  glen[1] = getd("gleny");
  glen[2] = getd("glenz");

  // centers (these will be overwritten dynamically later, but parse them anyway)
  center[0] = getd("centx");
  center[1] = getd("centy");
  center[2] = getd("centz");

  cglen[0] = getd("cglenx");
  cglen[1] = getd("cgleny");
  cglen[2] = getd("cglenz");

  fglen[0] = getd("fglenx");
  fglen[1] = getd("fgleny");
  fglen[2] = getd("fglenz");

  ccenter[0] = getd("ccentx");
  ccenter[1] = getd("ccenty");
  ccenter[2] = getd("ccentz");

  fcenter[0] = getd("fcentx");
  fcenter[1] = getd("fcenty");
  fcenter[2] = getd("fcentz");

  ofrac = getd("ofrac");
  dbg   = geti("dbg");

  // -------------------------
  // Ions (2 ions * 3 reals)
  // -------------------------
  ionq[0] = getd("ion1_q");
  ionc[0] = getd("ion1_c");
  ionr[0] = getd("ion1_r");

  ionq[1] = getd("ion2_q");
  ionc[1] = getd("ion2_c");
  ionr[1] = getd("ion2_r");
  
  ionq[2] = getd("ion3_q");
  ionc[2] = getd("ion3_c");
  ionr[2] = getd("ion3_r");

  // -------------------------
  // radii per LAMMPS type (4 reals)
  // -------------------------
  type_radius[0] = getd("rad_type0");
  type_radius[1] = getd("rad_type1");
  type_radius[2] = getd("rad_type2");
  type_radius[3] = getd("rad_type3");
  type_radius[4] = getd("rad_type4");

  // -------------------------
  // bookkeeping (keep your existing ones)
  // -------------------------
  force_flag = 0;
  fsum[0] = fsum[1] = fsum[2] = fsum[3] = 0.0;
  maxatom = atom->nmax;
  maxatom_energy = 0;
  
  
  center_initialized = 0;
  center_update_mode = 1;  // choose threshold mode by default
  center_thresh = 0.5;     // Å (typical: 0.25–1.0)
  center_alpha = 0.2;      // only used for lowpass


  diag_fp = nullptr;

    if (comm->me == 0) {
    diag_fp = fopen("iapbs_diag.log", "w");
    if (diag_fp) {
    fprintf(diag_fp,
        "# step nat0 nat ncopy  comx comy comz  "
        "xmin xmax ymin ymax zmin zmax  "
        "f_xlo f_xhi f_ylo f_yhi f_zlo f_zhi  "
        "g_xlo g_xhi g_ylo g_yhi g_zlo g_zhi  "
        "mtot\n");
    fflush(diag_fp);
  }
}

pb_grid_version = 0;
pb_grid_timestep = -1;
pb_nx = pb_ny = pb_nz = 0;
pb_origin[0] = pb_origin[1] = pb_origin[2] = 0.0;
pb_h[0] = pb_h[1] = pb_h[2] = 0.0;
pb_com1[0] = pb_com1[1] = pb_com1[2] = 0.0;
pb_com2[0] = pb_com2[1] = pb_com2[2] = 0.0;

pmf_fp = nullptr;
if (comm->me == 0) {
  pmf_fp = fopen("iapbs_pmf.log", "a");
  if (pmf_fp) {
    long pos = 0;
    fseek(pmf_fp, 0, SEEK_END);
    pos = ftell(pmf_fp);

    if (pos == 0) {
      fprintf(pmf_fp,
      "# step R use_diel use_kappa write_kappa calcforce calcenergy "
      "esEnergy0 npEnergy0 totalEnergy0 Ecoul_inter_kcal "
      "Fproj1 Fproj2 F1x F1y F1z F2x F2y F2z "
      "COM1x COM1y COM2x COM2y\n");
      fflush(pmf_fp);
    }
  }
}

}
/* ---------------------------------------------------------------------- */

FixIapbs::~FixIapbs()
{
  if (copymode) return;
  if (fhold) memory->destroy(fhold);

  if (comm->me == 0 && diag_fp) {
    fclose(diag_fp);
    diag_fp = nullptr;
  }

  if (comm->me == 0 && pmf_fp) {
    fclose(pmf_fp);
    pmf_fp = nullptr;
  }
/*delete [] elecfield_y;
  delete [] elecfield_x;
  delete [] elecfield_z;
  delete [] sx_Com;
  delete [] sy_Com;
  delete [] sz_Com;
  delete [] sE_unit_kcal;
  delete [] stype_Cm;*/
  //memory->destroy(sforce);
  }

 


/* ---------------------------------------------------------------------- */

int FixIapbs::setmask()
{
  //datamask_read = datamask_modify = 0;

  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixIapbs::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = ((Respa *) update->integrate)->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
 maxatom = atom->nmax;
memory->create(fhold, 3*maxatom, "iapbs:fhold");

  for (int i=0; i<3*atom->nmax; i++) fhold[i] = 0.0;
  if (comm->me == 0) {
    printf("\n[fix iapbs] --- APBS params (parsed from input) ---\n");
    printf("[fix iapbs] pdie=%.6g  sdie=%.6g  srad=%.6g  swin=%.6g  temp=%.6g\n",
           r_param[0], r_param[1], r_param[2], r_param[3], r_param[4]);
    printf("[fix iapbs] sdens=%.6g gamma=%.6g smpbe_vol=%.6g smpbe_size=%.6g\n",
           r_param[5], r_param[6], r_param[7], r_param[8]);

    printf("[fix iapbs] sim_type=%d nlev=%d chgm=%d pbe_mode=%d bcfl=%d srfm=%d\n",
           i_param[0], i_param[1], i_param[5], i_param[6], i_param[7], i_param[8]);
    printf("[fix iapbs] calcforce=%d calcenergy=%d nIons=%d dbg=%d ofrac=%.6g\n",
           i_param[9], i_param[10], i_param[21], dbg, ofrac);

    printf("[fix iapbs] grid=(%.6g %.6g %.6g) dime=(%d %d %d) pdime=(%d %d %d)\n",
           grid[0], grid[1], grid[2], dime[0], dime[1], dime[2], pdime[0], pdime[1], pdime[2]);

    printf("[fix iapbs] glen=(%.6g %.6g %.6g)\n", glen[0], glen[1], glen[2]);
    printf("[fix iapbs] center=(%.6g %.6g %.6g)\n", center[0], center[1], center[2]);
    printf("[fix iapbs] cglen=(%.6g %.6g %.6g) fglen=(%.6g %.6g %.6g)\n",
           cglen[0], cglen[1], cglen[2], fglen[0], fglen[1], fglen[2]);
    printf("[fix iapbs] ccenter=(%.6g %.6g %.6g) fcenter=(%.6g %.6g %.6g)\n",
           ccenter[0], ccenter[1], ccenter[2], fcenter[0], fcenter[1], fcenter[2]);

    printf("[fix iapbs] ion1 q=%.6g c=%.6g r=%.6g | ion2 q=%.6g c=%.6g r=%.6g\n",
           ionq[0], ionc[0], ionr[0], ionq[1], ionc[1], ionr[1]);

    printf("[fix iapbs] type radii: t1=%.6g t2=%.6g t3=%.6g t4=%.6g\n",
           type_radius[1], type_radius[2], type_radius[3], type_radius[4]);
    printf("[fix iapbs] --------------------------------------\n\n");
    fflush(stdout);
  }
}


/* ---------------------------------------------------------------------- */

void FixIapbs::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style, "^respa")) {
    auto respa = dynamic_cast<Respa *>(update->integrate);
    respa->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag, ilevel_respa, 0);
    respa->copy_f_flevel(ilevel_respa);
  } else {
    post_force(vflag);
  }
}

/* ---------------------------------------------------------------------- */

void FixIapbs::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */
void FixIapbs::get_dna_coms(double com1[3], double com2[3]) const
{
  com1[0] = pb_com1[0];
  com1[1] = pb_com1[1];
  com1[2] = pb_com1[2];

  com2[0] = pb_com2[0];
  com2[1] = pb_com2[1];
  com2[2] = pb_com2[2];
}

void FixIapbs::post_force(int vflag)
{
  // --- only support single MPI rank for now ---
  /*if (comm->nprocs != 1) {
    error->all(FLERR, "fix iapbs: for now run with 1 MPI rank (comm->nprocs==1)");
  }*/
 // --- (A) resize fhold if needed ---
  if (atom->nmax > maxatom) {
    maxatom = atom->nmax;
    if (fhold) memory->destroy(fhold);
    memory->create(fhold, 3*maxatom, "iapbs:fhold");
    for (int i = 0; i < 3*maxatom; i++) fhold[i] = 0.0;
  }
  static bigint last_step = -1;
static int calls_this_step = 0;

if (update->ntimestep != last_step) {
  last_step = update->ntimestep;
  calls_this_step = 0;
}
calls_this_step++;
if (comm->me == 0 && calls_this_step > 1) {
  fprintf(stderr,"[iapbs] WARNING post_force called %d times at step " BIGINT_FORMAT "\n",
          calls_this_step, update->ntimestep);
}



const double xlo = domain->boxlo[0];
const double ylo = domain->boxlo[1];
const double zlo = domain->boxlo[2];
const double Lx  = domain->prd[0];
const double Ly  = domain->prd[1];
const double Lz  = domain->prd[2];


// -----------------------------------------------------------------------------
// Collect DNA atoms in this fix group
// -----------------------------------------------------------------------------
double **f = atom->f;
int *mask = atom->mask;
double *q = atom->q;
int *type = atom->type;
int nlocal = atom->nlocal;
int *mol = atom->molecule;

std::vector<int> local_index;
local_index.reserve(nlocal);

for (int i = 0; i < nlocal; i++) {
  if (mask[i] & groupbit) local_index.push_back(i);
}

int nat0 = (int)local_index.size();
if (nat0 == 0) return;

// Reuse held force on non-APBS steps
if (update->ntimestep % nevery) {
  for (int ii = 0; ii < nat0; ii++) {
    int i = local_index[ii];
    f[i][0] += fhold[3*i + 0];
    f[i][1] += fhold[3*i + 1];
    f[i][2] += fhold[3*i + 2];
  }
  return;
}

// -----------------------------------------------------------------------------
// MPI-safe assembly
// -----------------------------------------------------------------------------
int nat0_local = nat0;
int nat0_global = 0;
MPI_Allreduce(&nat0_local, &nat0_global, 1, MPI_INT, MPI_SUM, world);

if (nat0_global == 0) return;

const int N0 = nat0_global;

// Build compact tag->group-index map for the fix group
std::vector<tagint> local_tags(nat0_local);
for (int ii = 0; ii < nat0_local; ii++) {
  int i = local_index[ii];
  local_tags[ii] = atom->tag[i];
}

int nprocs = comm->nprocs;
std::vector<int> counts(nprocs), displs(nprocs);

MPI_Allgather(&nat0_local, 1, MPI_INT, counts.data(), 1, MPI_INT, world);

displs[0] = 0;
for (int p = 1; p < nprocs; p++) displs[p] = displs[p-1] + counts[p-1];

std::vector<tagint> all_tags(N0);
MPI_Allgatherv(local_tags.data(), nat0_local, MPI_LMP_TAGINT,
               all_tags.data(), counts.data(), displs.data(), MPI_LMP_TAGINT,
               world);

std::sort(all_tags.begin(), all_tags.end());

for (int k = 1; k < N0; k++) {
  if (all_tags[k] == all_tags[k-1]) {
    error->all(FLERR, "fix iapbs: duplicate group tag encountered");
  }
}
// -----------------------------------------------------------------------------
// Build middle-copy arrays from WRAPPED coordinates
// -----------------------------------------------------------------------------
std::vector<double> x0(N0, 0.0), y0(N0, 0.0), z0(N0, 0.0);
std::vector<double> qraw0(N0, 0.0), q0(N0, 0.0), r0(N0, 0.0), m0(N0, 0.0), mol0d(N0, 0.0);
std::vector<double> xu0(N0, 0.0), yu0(N0, 0.0), zu0(N0, 0.0);
std::vector<int> present(N0, 0);
imageint *image = atom->image;
for (int ii = 0; ii < nat0_local; ii++) {
  int i = local_index[ii];

  tagint id = atom->tag[i];

  auto it = std::lower_bound(all_tags.begin(), all_tags.end(), id);
  if (it == all_tags.end() || *it != id) {
    error->all(FLERR, "fix iapbs: atom tag not found in group tag map");
  }
  int idx = static_cast<int>(it - all_tags.begin());

  const double *xx = atom->x[i];
  if (!std::isfinite(xx[0]) || !std::isfinite(xx[1]) || !std::isfinite(xx[2])) {
    error->all(FLERR, "fix iapbs: NaN/Inf in wrapped coordinates");
  }

  const int ti = type[i];
  if (ti < 1 || ti > 4) {
    error->all(FLERR, "fix iapbs: atom type outside 1..4 for radius mapping");
  }

  if (!std::isfinite(type_radius[ti]) || type_radius[ti] <= 0.0) {
    error->all(FLERR, "fix iapbs: invalid atomic radius");
  }

  if (!std::isfinite(q[i])) {
  error->all(FLERR, "fix iapbs: NaN/Inf in charge");
  }

  x0[idx] = xx[0];
  y0[idx] = xx[1];
  z0[idx] = xx[2];

  // decode image flags
  const imageint img = image[i];
  const int ix = (img & IMGMASK) - IMGMAX;
  const int iy = (img >> IMGBITS & IMGMASK) - IMGMAX;
  const int iz = (img >> IMG2BITS) - IMGMAX;

  // temporary unwrapped coordinates
  xu0[idx] = xx[0] + ix * Lx;
  yu0[idx] = xx[1] + iy * Ly;
  zu0[idx] = xx[2] + iz * Lz;

  double qraw = q[i];
  double qeff = qraw;   // later replace with screening model

  qraw0[idx] = qraw;    // <-- add this line
  q0[idx]    = qeff;

  r0[idx]   = type_radius[ti];
  m0[idx]   = atom->mass[ti];
  mol0d[idx]= (double) mol[i];
  present[idx] = 1;
}

MPI_Allreduce(MPI_IN_PLACE, x0.data(),    N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, y0.data(),    N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, z0.data(),    N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, qraw0.data(), N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, q0.data(),    N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, r0.data(),    N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, m0.data(),    N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, mol0d.data(), N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, present.data(), N0, MPI_INT, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, xu0.data(), N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, yu0.data(), N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(MPI_IN_PLACE, zu0.data(), N0, MPI_DOUBLE, MPI_SUM, world);


if (comm->me == 0) {
  static int printed_charge_info_once = 0;
  if (!printed_charge_info_once) {
    double qmin = 1e300, qmax = -1e300;
    int nzero = 0;

    for (int k = 0; k < N0; k++) {
      qmin = std::min(qmin, q0[k]);
      qmax = std::max(qmax, q0[k]);
      if (q0[k] == 0.0) nzero++;
    }

    fprintf(stderr,
      "[iapbs] charge range: qmin=%g qmax=%g zero_charge_atoms=%d / %d\n",
      qmin, qmax, nzero, N0);
    fflush(stderr);

    printed_charge_info_once = 1;
  }
}

for (int k = 0; k < N0; k++) {
  if (present[k] != 1) {
    error->all(FLERR, "fix iapbs: missing atom in stitched assembly");
  }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

auto minimg = [](double d, double L) {
  return d - std::nearbyint(d / L) * L;   // [-L/2, +L/2]
};

auto wrap_to_cell = [](double u, double lo, double L) {
  return u - std::floor((u - lo) / L) * L; // [lo, lo+L)
};

auto com_of_ids = [&](const std::vector<int>& ids, double &cx, double &cy, double &cz) {
  double mt = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
  for (int k : ids) {
    const double mk = m0[k];
    mt += mk;
    sx += mk * x0[k];
    sy += mk * y0[k];
    sz += mk * z0[k];
  }
  if (mt <= 0.0) error->all(FLERR, "fix iapbs: mt<=0 while computing COM");
  cx = sx / mt;
  cy = sy / mt;
  cz = sz / mt;
};

auto com_of_ids_from = [&](const std::vector<int>& ids,
                           const std::vector<double>& xx,
                           const std::vector<double>& yy,
                           const std::vector<double>& zz,
                           double &cx, double &cy, double &cz) {
  double mt = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
  for (int k : ids) {
    const double mk = m0[k];
    mt += mk;
    sx += mk * xx[k];
    sy += mk * yy[k];
    sz += mk * zz[k];
  }
  if (mt <= 0.0) error->all(FLERR, "fix iapbs: mt<=0 while computing COM");
  cx = sx / mt;
  cy = sy / mt;
  cz = sz / mt;
};
// -----------------------------------------------------------------------------
// Split atoms into DNA1 / DNA2
// -----------------------------------------------------------------------------
std::vector<int> dna1, dna2;
dna1.reserve(N0/2);
dna2.reserve(N0/2);

for (int k = 0; k < N0; k++) {
  long long mid = (long long) std::llround(mol0d[k]);
  if (mid == 1) dna1.push_back(k);
  else if (mid == 2) dna2.push_back(k);
  else error->all(FLERR, "fix iapbs: expected only molecule IDs 1 and 2 in DNA group");
}

if (dna1.empty() || dna2.empty()) {
  error->all(FLERR, "fix iapbs: DNA1 or DNA2 is empty");
}

// -----------------------------------------------------------------------------
// Anchor-based XY reconstruction
// For rigid molecules this is safer than chaining through atom IDs.
// z stays wrapped and untouched.
// -----------------------------------------------------------------------------
/*auto anchor_reconstruct_xy = [&](const std::vector<int>& ids) {
  if (ids.empty()) return;

  const int ka = ids[0];   // anchor atom
  const double xa = x0[ka];
  const double ya = y0[ka];

  for (int k : ids) {
    x0[k] = xa + minimg(x0[k] - xa, Lx);
    y0[k] = ya + minimg(y0[k] - ya, Ly);
    // z0[k] unchanged
  }
};

anchor_reconstruct_xy(dna1);
anchor_reconstruct_xy(dna2);*/

auto wrap_near = [](double u, double ref, double L) {
  return u - std::nearbyint((u - ref) / L) * L;
};

auto reconstruct_from_image_flags_xy = [&](const std::vector<int>& ids,
                                           double refx, double refy) {
  if (ids.empty()) return;

  for (int k : ids) {
    x0[k] = wrap_near(xu0[k], refx, Lx);
    y0[k] = wrap_near(yu0[k], refy, Ly);
  }
};

double c1x_u, c1y_u, c1z_u, c2x_u, c2y_u, c2z_u;
com_of_ids_from(dna1, xu0, yu0, zu0, c1x_u, c1y_u, c1z_u);
com_of_ids_from(dna2, xu0, yu0, zu0, c2x_u, c2y_u, c2z_u);

reconstruct_from_image_flags_xy(dna1, c1x_u, c1y_u);
reconstruct_from_image_flags_xy(dna2, c2x_u, c2y_u);



auto print_mol_bounds = [&](const char* name, const std::vector<int>& ids) {
  double xmin = 1e300, xmax = -1e300;
  double ymin = 1e300, ymax = -1e300;
  double zmin = 1e300, zmax = -1e300;

  for (int k : ids) {
    xmin = std::min(xmin, x0[k]); xmax = std::max(xmax, x0[k]);
    ymin = std::min(ymin, y0[k]); ymax = std::max(ymax, y0[k]);
    zmin = std::min(zmin, z0[k]); zmax = std::max(zmax, z0[k]);
  }

  fprintf(stderr,
    "[iapbs] %s bounds after image reconstruction: x[%g,%g] y[%g,%g] z[%g,%g] span=(%g,%g,%g)\n",
    name, xmin, xmax, ymin, ymax, zmin, zmax,
    xmax-xmin, ymax-ymin, zmax-zmin);
};

if (comm->me == 0) {
  print_mol_bounds("DNA1", dna1);
  print_mol_bounds("DNA2", dna2);
}
// Optional debug: COMs after anchor reconstruction
double c1x, c1y, c1z, c2x, c2y, c2z;
com_of_ids(dna1, c1x, c1y, c1z);
com_of_ids(dna2, c2x, c2y, c2z);

if (comm->me == 0) {
  fprintf(stderr,
    "[iapbs] COM after anchor-XY reconstruction: c1=(%g,%g,%g) c2=(%g,%g,%g)\n",
    c1x,c1y,c1z, c2x,c2y,c2z);
}

// -----------------------------------------------------------------------------
// Put DNA2 into minimum-image position relative to DNA1 in XY only
// -----------------------------------------------------------------------------
/*{
  const double dx = minimg(c2x - c1x, Lx);
  const double dy = minimg(c2y - c1y, Ly);

  const double shift2x = (c1x + dx) - c2x;
  const double shift2y = (c1y + dy) - c2y;

  for (int k : dna2) {
    x0[k] += shift2x;
    y0[k] += shift2y;
  }

  com_of_ids(dna1, c1x, c1y, c1z);
  com_of_ids(dna2, c2x, c2y, c2z);

  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] COM after XY min-image: c1=(%g,%g,%g) c2=(%g,%g,%g) dxy=(%g,%g)\n",
      c1x,c1y,c1z, c2x,c2y,c2z, c2x-c1x, c2y-c1y);
  }
}*/
{
  const double dx = minimg(c2x - c1x, Lx);
  const double dy = minimg(c2y - c1y, Ly);
  const double dz = minimg(c2z - c1z, Lz);
  

  if (comm->me == 0) {
    const double dx_raw = c2x - c1x;
    const double dy_raw = c2y - c1y;
    const double dz_raw = c2z - c1z;
    fprintf(stderr,
      "[iapbs] raw COM delta=(%g,%g,%g)  minimg delta=(%g,%g,%g)\n",
      dx_raw, dy_raw, dz_raw, dx, dy, dz);
  }


  const double shift2x = (c1x + dx) - c2x;
  const double shift2y = (c1y + dy) - c2y;
  const double shift2z_dbg = (c1z + dz) - c2z; // debug only, not applied

  for (int k : dna2) {
    x0[k] += shift2x;
    y0[k] += shift2y;
    //z0[k] += shift2z;
  }
  const double zmid = zlo + 0.5 * Lz;

  // Put each atom into the z-image nearest the box middle
  for (int k : dna1) z0[k] = wrap_near(z0[k], zmid, Lz);
  for (int k : dna2) z0[k] = wrap_near(z0[k], zmid, Lz);

  // Recompute COMs after z compactification
  //double c1x, c1y, c1z, c2x, c2y, c2z;
  com_of_ids(dna1, c1x, c1y, c1z);
  com_of_ids(dna2, c2x, c2y, c2z);

  // Shift each DNA so its COM is exactly at the box middle in z
  const double shift1z = zmid - c1z;
  const double shift2z = zmid - c2z;

  for (int k : dna1) z0[k] += shift1z;
  for (int k : dna2) z0[k] += shift2z;

  // Recompute COMs again after final z-centering
  com_of_ids(dna1, c1x, c1y, c1z);
  com_of_ids(dna2, c2x, c2y, c2z);
  

  pb_com1[0] = c1x; pb_com1[1] = c1y; pb_com1[2] = c1z;
  pb_com2[0] = c2x; pb_com2[1] = c2y; pb_com2[2] = c2z;


  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] COM after XYZ min-image: c1=(%g,%g,%g) c2=(%g,%g,%g) d=(%g,%g,%g)\n",
      c1x,c1y,c1z, c2x,c2y,c2z, c2x-c1x, c2y-c1y, c2z-c1z);
  }
}

// -----------------------------------------------------------------------------
// Set APBS center to the pair midpoint in XY; do not translate coordinates
// -----------------------------------------------------------------------------
/*{
  const double midx = 0.5 * (c1x + c2x);
  const double midy = 0.5 * (c1y + c2y);

  center[0] = midx;
  center[1] = midy;
  center[2] = zlo + 0.5 * Lz;   // keep this for the first test

  ccenter[0] = center[0];
  ccenter[1] = center[1];
  ccenter[2] = center[2];

  fcenter[0] = center[0];
  fcenter[1] = center[1];
  fcenter[2] = center[2];

  com_of_ids(dna1, c1x, c1y, c1z);
  com_of_ids(dna2, c2x, c2y, c2z);

  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] pair midpoint used as APBS center: c1=(%g,%g,%g) c2=(%g,%g,%g) center=(%g,%g,%g)\n",
      c1x,c1y,c1z, c2x,c2y,c2z, center[0],center[1],center[2]);
  }
}*/
{
  const double midx = 0.5 * (c1x + c2x);
  const double midy = 0.5 * (c1y + c2y);
  const double midz = 0.5 * (c1z + c2z);

 /* center[0] = midx;
  center[1] = midy;
  //center[2] = midz;
  center[2] = zlo + 0.5 * Lz;*/

  center[0] = xlo + 0.5 * Lx;
  center[1] = ylo + 0.5 * Ly;
  center[2] = zlo + 0.5 * Lz;

  ccenter[0] = center[0];
  ccenter[1] = center[1];
  ccenter[2] = center[2];

  fcenter[0] = center[0];
  fcenter[1] = center[1];
  fcenter[2] = center[2];

  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] pair midpoint used as APBS center: c1=(%g,%g,%g) c2=(%g,%g,%g) center=(%g,%g,%g)\n",
      c1x,c1y,c1z, c2x,c2y,c2z, center[0],center[1],center[2]);
  }
}

// -----------------------------------------------------------------------------
// Sanity checks on middle copy
// -----------------------------------------------------------------------------
{
  double xmin0 = 1e300, xmax0 = -1e300;
  double ymin0 = 1e300, ymax0 = -1e300;
  double zmin0 = 1e300, zmax0 = -1e300;
  double d2min = 1e300;
  int bi = -1, bj = -1;

  for (int k = 0; k < N0; k++) {
    xmin0 = std::min(xmin0, x0[k]); xmax0 = std::max(xmax0, x0[k]);
    ymin0 = std::min(ymin0, y0[k]); ymax0 = std::max(ymax0, y0[k]);
    zmin0 = std::min(zmin0, z0[k]); zmax0 = std::max(zmax0, z0[k]);
  }

  for (int i : dna1) {
    for (int j : dna2) {
      const double dx = x0[i] - x0[j];
      const double dy = y0[i] - y0[j];
      const double dz = z0[i] - z0[j];
      const double d2 = dx*dx + dy*dy + dz*dz;
      if (d2 < d2min) {
        d2min = d2;
        bi = i;
        bj = j;
      }
    }
  }

  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] middle-copy bounds: x[%g,%g] y[%g,%g] z[%g,%g]\n",
      xmin0, xmax0, ymin0, ymax0, zmin0, zmax0);
    fprintf(stderr,
      "[iapbs] middle-copy min DNA1-DNA2 distance = %g (i=%d j=%d)\n",
      std::sqrt(d2min), bi, bj);
    fprintf(stderr,
      "[iapbs] middle-copy z-span = %g  centerz=%g\n",
      zmax0 - zmin0, center[2]);
  }

  if ((zmax0 - zmin0) > 2.0 * Lz) {
  error->all(FLERR, "fix iapbs: middle-copy z-span suspiciously large before replication");
}
}

// -----------------------------------------------------------------------------
// Build explicit z replicas: -Lz, 0, +Lz
// -----------------------------------------------------------------------------
const bool use_z_replicas = false;   // false = send only middle/original copy to APBS
const int ncopy = use_z_replicas ? 3 : 1;
const int mid_copy = use_z_replicas ? 1 : 0;

const int nat = ncopy * N0;

/*std::vector<double> ax(nat), ay(nat), az(nat);
std::vector<double> arad(nat), aq(nat);

for (int k = 0; k < N0; k++) {
  int k0 = 0*N0 + k;
  ax[k0]   = x0[k];
  ay[k0]   = y0[k];
  az[k0]   = z0[k] - Lz;
  aq[k0]   = q0[k];
  arad[k0] = r0[k];

  int k1 = 1*N0 + k;
  ax[k1]   = x0[k];
  ay[k1]   = y0[k];
  az[k1]   = z0[k];
  aq[k1]   = q0[k];
  arad[k1] = r0[k];

  int k2 = 2*N0 + k;
  ax[k2]   = x0[k];
  ay[k2]   = y0[k];
  az[k2]   = z0[k] + Lz;
  aq[k2]   = q0[k];
  arad[k2] = r0[k];
}*/
std::vector<double> ax(nat, 0.0);
std::vector<double> ay(nat, 0.0);
std::vector<double> az(nat, 0.0);
std::vector<double> aq(nat, 0.0);
std::vector<double> arad(nat, 0.0);

for (int icopy = 0; icopy < ncopy; icopy++) {
  const double zshift = double(icopy - mid_copy) * Lz;

  for (int k = 0; k < N0; k++) {
    const int idx = icopy * N0 + k;

    ax[idx] = x0[k];
    ay[idx] = y0[k];
    az[idx] = z0[k] + zshift;

    aq[idx] = q0[k];
    arad[idx] = r0[k];
  }
}

if (comm->me == 0 && use_z_replicas) {
if (comm->me == 0) {
  const int i0 = 182;
  const int i1 = 422;
  const int i2 = 662;

  fprintf(stderr, "\n[iapbs] DEBUG exact APBS indices 182 / 422 / 662\n");
  fprintf(stderr, "  idx %d : (%.16f, %.16f, %.16f)\n", i0, ax[i0], ay[i0], az[i0]);
  fprintf(stderr, "  idx %d : (%.16f, %.16f, %.16f)\n", i1, ax[i1], ay[i1], az[i1]);
  fprintf(stderr, "  idx %d : (%.16f, %.16f, %.16f)\n", i2, ax[i2], ay[i2], az[i2]);

  fprintf(stderr, "  x422-x182 = %.16e\n", ax[i1] - ax[i0]);
  fprintf(stderr, "  x662-x182 = %.16e\n", ax[i2] - ax[i0]);
  fprintf(stderr, "  y422-y182 = %.16e\n", ay[i1] - ay[i0]);
  fprintf(stderr, "  y662-y182 = %.16e\n", ay[i2] - ay[i0]);
  fprintf(stderr, "  z422-z182 = %.16e\n", az[i1] - az[i0]);
  fprintf(stderr, "  z662-z182 = %.16e\n", az[i2] - az[i0]);
  fflush(stderr);
}}
/*if (comm->me == 0) {
  fprintf(stderr, "[iapbs] replica block samples:\n");
  fprintf(stderr, "  block -Lz: atom0 = (%g, %g, %g)\n", ax[0], ay[0], az[0]);
  fprintf(stderr, "  block  0 : atom0 = (%g, %g, %g)\n", ax[N0], ay[N0], az[N0]);
  fprintf(stderr, "  block +Lz: atom0 = (%g, %g, %g)\n", ax[2*N0], ay[2*N0], az[2*N0]);
}*/
auto print_block_bounds = [&](const char* name, int off) {
  double xmin = 1e300, xmax = -1e300;
  double ymin = 1e300, ymax = -1e300;
  double zmin = 1e300, zmax = -1e300;

  for (int k = 0; k < N0; k++) {
    xmin = std::min(xmin, ax[off + k]); xmax = std::max(xmax, ax[off + k]);
    ymin = std::min(ymin, ay[off + k]); ymax = std::max(ymax, ay[off + k]);
    zmin = std::min(zmin, az[off + k]); zmax = std::max(zmax, az[off + k]);
  }

  fprintf(stderr,
    "[iapbs] %s bounds: x[%g,%g] y[%g,%g] z[%g,%g]\n",
    name, xmin, xmax, ymin, ymax, zmin, zmax);
};

if (comm->me == 0) {
  if (use_z_replicas) {
  print_block_bounds("block -Lz", 0);
  print_block_bounds("block  0 ", N0);
  print_block_bounds("block +Lz", 2*N0);
  }
  else {
    print_block_bounds("single block", 0);
  }
}
{
  double maxdx = 0.0, maxdy = 0.0, maxdz = 0.0;
  for (int k = 0; k < nat; k++) {
    maxdx = std::max(maxdx, std::fabs(ax[k] - center[0]));
    maxdy = std::max(maxdy, std::fabs(ay[k] - center[1]));
    maxdz = std::max(maxdz, std::fabs(az[k] - center[2]));
  }

  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] ALL-REPLICA extents from APBS center: maxdx=%g maxdy=%g maxdz=%g\n",
      maxdx, maxdy, maxdz);
    fprintf(stderr,
      "[iapbs] fglen/2 = (%g %g %g)  margins = (%g %g %g)\n",
      0.5*fglen[0], 0.5*fglen[1], 0.5*fglen[2],
      0.5*fglen[0] - maxdx,
      0.5*fglen[1] - maxdy,
      0.5*fglen[2] - maxdz);
  }
}

/*
//Centering in the middle of com of both 
    double comx = 0.0, comy = 0.0, comz = 0.0;
  double mtot = 0.0;
  for (int k = 0; k < N0; k++) {
    mtot += m0[k];
    comx += m0[k] * x0[k];
    comy += m0[k] * y0[k];
    comz += m0[k] * z0[k];
  }
  comx /= mtot; comy /= mtot; comz /= mtot;
  
  if (!std::isfinite(mtot) || mtot <= 0.0 ||
    !std::isfinite(comx) || !std::isfinite(comy) || !std::isfinite(comz)) {
  error->all(FLERR, "fix iapbs: COM invalid (NaN/Inf or mtot<=0)");
}

  //exit(EXIT_FAILURE);
  // --- dynamic centering each step --- 
  // (you chose: grid_centering_mode=0 and update center[] ourselves) Prepišemo Com glede na com trenunte sitacije med DNA 
  double com_new[3] = {comx, comy, comz};


// Use the chosen smoothed/held center for APBS
center[0]  = com_new[0]; center[1]  = com_new[1]; center[2]  = com_new[2];
ccenter[0] = com_new[0]; ccenter[1] = com_new[1]; ccenter[2] = com_new[2];
fcenter[0] = com_new[0]; fcenter[1] = com_new[1]; fcenter[2] = com_new[2];*/


// 1) collect unique molecule IDs
/*std::vector<long long> mol_ids;
mol_ids.reserve(4);

for (int k = 0; k < N0; k++) {
  long long mid = llround(mol0d[k]);
  if (mid == 0) continue;

  bool found = false;
  for (int j = 0; j < (int)mol_ids.size(); j++) {
    if (mol_ids[j] == mid) { found = true; break; }
  }
  if (!found) mol_ids.push_back(mid);
}

if ((int)mol_ids.size() != 2) {
  if (comm->me == 0) {
    fprintf(stderr,
      "[iapbs] ERROR: midpoint centering expects exactly 2 molecule IDs, found %d\n",
      (int)mol_ids.size());
    fprintf(stderr, "[iapbs] mol IDs:");
    for (int j = 0; j < (int)mol_ids.size(); j++) fprintf(stderr, " %lld", mol_ids[j]);
    fprintf(stderr, "\n");
    fflush(stderr);
  }
  error->all(FLERR, "fix iapbs: midpoint centering requires exactly 2 molecules");
}

// 2) compute mass-weighted COM for each DNA
double comx_dna[2] = {0.0, 0.0};
double comy_dna[2] = {0.0, 0.0};
double comz_dna[2] = {0.0, 0.0};
double mt_dna[2]   = {0.0, 0.0};

for (int im = 0; im < 2; im++) {
  const long long mid = mol_ids[im];

  for (int k = 0; k < N0; k++) {
    long long mk = llround(mol0d[k]);
    if (mk != mid) continue;

    const double mk_mass = m0[k];
    mt_dna[im]   += mk_mass;
    comx_dna[im] += mk_mass * x0[k];
    comy_dna[im] += mk_mass * y0[k];
    comz_dna[im] += mk_mass * z0[k];
  }

  if (!std::isfinite(mt_dna[im]) || mt_dna[im] <= 0.0) {
    error->all(FLERR, "fix iapbs: invalid molecule mass while computing DNA COM");
  }

  comx_dna[im] /= mt_dna[im];
  comy_dna[im] /= mt_dna[im];
  comz_dna[im] /= mt_dna[im];

  if (!std::isfinite(comx_dna[im]) || !std::isfinite(comy_dna[im]) || !std::isfinite(comz_dna[im])) {
    error->all(FLERR, "fix iapbs: NaN/Inf in DNA COM");
  }
}

// 3) midpoint between the two COMs
double comx = 0.5 * (comx_dna[0] + comx_dna[1]);
double comy = 0.5 * (comy_dna[0] + comy_dna[1]);
double comz = 0.5 * (comz_dna[0] + comz_dna[1]);

if (!std::isfinite(comx) || !std::isfinite(comy) || !std::isfinite(comz)) {
  error->all(FLERR, "fix iapbs: midpoint COM invalid (NaN/Inf)");
}

// Optional debug print
if (comm->me == 0) {
  fprintf(stderr,
    "[iapbs] midpoint-centering: COM1=(%.6f %.6f %.6f) COM2=(%.6f %.6f %.6f) MID=(%.6f %.6f %.6f)\n",
    comx_dna[0], comy_dna[0], comz_dna[0],
    comx_dna[1], comy_dna[1], comz_dna[1],
    comx, comy, comz);
  fflush(stderr);
}

// --- dynamic centering each step ---
double com_new[3] = {comx, comy, comz};
*/
// Use chosen center for APBS
/*double com_new[3] = {comx, comy, comz};
center[0]  = com_new[0]; center[1]  = com_new[1]; center[2]  = com_new[2];
ccenter[0] = com_new[0]; ccenter[1] = com_new[1]; ccenter[2] = com_new[2];
fcenter[0] = com_new[0]; fcenter[1] = com_new[1]; fcenter[2] = com_new[2];*/


  // --- APBS outputs ---
  // energies (arrays sized by NOSH_MAXCALC from APBS headers) apbsdrv_ can run multiple “calculations” internally (APBS calls them “calcs”). NOSH_MAXCALC is a constant from iAPBS headers
  double esEnergy[NOSH_MAXCALC] = {0.0};
  double npEnergy[NOSH_MAXCALC] = {0.0};

  std::vector<double> apbsdx(nat), apbsdy(nat), apbsdz(nat); //definiraš array ki jih APBS lahko vrne
  std::vector<double> apbsqfx(nat), apbsqfy(nat), apbsqfz(nat);
  std::vector<double> apbsibx(nat), apbsiby(nat), apbsibz(nat);
  std::vector<double> apbsnpx(nat), apbsnpy(nat), apbsnpz(nat);
  std::vector<double> apbsdbx(nat), apbsdby(nat), apbsdbz(nat);

  //optionally return grid data (potential grids etc.). If you keep all the write flags off (write_pot=0 etc.), you can pass dummy placeholders like this.
  //double apbsgrid_meta[13] = {0.0};
  //double *apbsgrid[1] = {nullptr};
  //double *apbsgrid[3] = {nullptr, nullptr, nullptr};
  // nat passed by pointer
  int nat_in = nat;

  // apbsdrv signature expects ion arrays sized MAXION
  // safest: create local MAXION arrays and fill first i_param[21] entries
  double ionq_full[MAXION] = {0.0};
  double ionc_full[MAXION] = {0.0};
  double ionr_full[MAXION] = {0.0};

  int nIons = i_param[21]; //nions je stevilo ionov
  if (nIons > MAXION) error->all(FLERR, "fix iapbs: nIons > MAXION");
  for (int k = 0; k < nIons; k++) {
    ionq_full[k] = ionq[k];
    ionc_full[k] = ionc[k];
    ionr_full[k] = ionr[k];
  }


/*if (comm->me==0) {
  printf("DEBUG: coord bounds x[%g,%g] y[%g,%g] z[%g,%g]\n", xmin,xmax,ymin,ymax,zmin,zmax);
  printf("DEBUG: APBS domain x[%g,%g]\n", center[0]-0.5*glen[0], center[0]+0.5*glen[0]);
  printf("DEBUG: APBS domain y[%g,%g]\n", center[1]-0.5*glen[1], center[1]+0.5*glen[1]);
  printf("DEBUG: APBS domain z[%g,%g]\n", center[2]-0.5*glen[2], center[2]+0.5*glen[2]);
}
*/
  //cout<<grid[0]<<endl;
 // Compute bounds of the coordinates actually sent to APBS (ax/ay/az)
 double maxdx = 0.0, maxdy = 0.0, maxdz = 0.0;
for (int k = 0; k < N0; k++) {
  maxdx = std::max(maxdx, fabs(x0[k] - center[0]));
  maxdy = std::max(maxdy, fabs(y0[k] - center[1]));
  maxdz = std::max(maxdz, fabs(z0[k] - center[2]));
}

if (comm->me == 0) {
  fprintf(stderr,
    "[iapbs] real extents from center: maxdx=%.3f maxdy=%.3f maxdz=%.3f\n",
    maxdx, maxdy, maxdz);

  fprintf(stderr,
    "[iapbs] fglen/2 = (%.3f %.3f %.3f)  margins = (%.3f %.3f %.3f)\n",
    0.5*fglen[0], 0.5*fglen[1], 0.5*fglen[2],
    0.5*fglen[0]-maxdx, 0.5*fglen[1]-maxdy, 0.5*fglen[2]-maxdz);
  fflush(stderr);
}
double xmin = 1e300, xmax = -1e300;
double ymin = 1e300, ymax = -1e300;
double zmin = 1e300, zmax = -1e300;
for (int k = 0; k < nat; k++) {
  xmin = std::min(xmin, ax[k]); xmax = std::max(xmax, ax[k]);
  ymin = std::min(ymin, ay[k]); ymax = std::max(ymax, ay[k]);
  zmin = std::min(zmin, az[k]); zmax = std::max(zmax, az[k]);
}

// Fine and overall domain bounds from centers + lengths
double fxlo = fcenter[0] - 0.5*fglen[0], fxhi = fcenter[0] + 0.5*fglen[0];
double fylo = fcenter[1] - 0.5*fglen[1], fyhi = fcenter[1] + 0.5*fglen[1];
double fzlo = fcenter[2] - 0.5*fglen[2], fzhi = fcenter[2] + 0.5*fglen[2];

double gxlo = center[0] - 0.5*glen[0], gxhi = center[0] + 0.5*glen[0];
double gylo = center[1] - 0.5*glen[1], gyhi = center[1] + 0.5*glen[1];
double gzlo = center[2] - 0.5*glen[2], gzhi = center[2] + 0.5*glen[2];

// NaN/Inf guard (catches the real failure point early)
auto bad = [](double v){ return (!std::isfinite(v)); };
if (
    bad(center[0]) || bad(center[1]) || bad(center[2]) ||
    bad(glen[0]) || bad(glen[1]) || bad(glen[2]) ||
    bad(fglen[0]) || bad(fglen[1]) || bad(fglen[2])) {
  if (comm->me == 0) {
    fprintf(stderr, "[iapbs] NaN/Inf detected before apbsdrv_ at step %lld\n",
            (long long)update->ntimestep);
    fprintf(stderr, "  center=(%g %g %g)\n", center[0], center[1], center[2]);
    fprintf(stderr, "  glen=(%g %g %g) fglen=(%g %g %g)\n",
            glen[0], glen[1], glen[2], fglen[0], fglen[1], fglen[2]);
    fflush(stderr);
  }
  error->all(FLERR, "fix iapbs: NaN/Inf in geometry inputs before apbsdrv_");
}

// Write one line of diagnostics
if (comm->me == 0 && diag_fp) {
  fprintf(diag_fp,
    "%lld %d %d %d    "
    "%.12e %.12e %.12e %.12e %.12e %.12e  "
    "%.12e %.12e %.12e %.12e %.12e %.12e  "
    "%.12e %.12e %.12e %.12e %.12e %.12e  ",
    (long long)update->ntimestep, N0, nat, ncopy,
   
    xmin, xmax, ymin, ymax, zmin, zmax,
    fxlo, fxhi, fylo, fyhi, fzlo, fzhi,
    gxlo, gxhi, gylo, gyhi, gzlo, gzhi
  );
  fflush(diag_fp);
}

if (comm->me == 0) {
  fprintf(stderr, "[iapbs] DEBUG before apbsdrv_: nat_in=%d N0=%d\n", nat_in, N0);

  fprintf(stderr, "[iapbs] center=(%.6f %.6f %.6f)  ccenter=(%.6f %.6f %.6f)  fcenter=(%.6f %.6f %.6f)\n",
          center[0], center[1], center[2],
          ccenter[0], ccenter[1], ccenter[2],
          fcenter[0], fcenter[1], fcenter[2]);

  auto dump_one = [&](int j) {
    fprintf(stderr, "[iapbs] j=%d  (%.6f %.6f %.6f)\n", j, ax[j], ay[j], az[j]);
  };

  // print first few atoms
  int nprint = std::min(nat_in, 12);
  fprintf(stderr, "[iapbs] First %d coords:\n", nprint);
  for (int j = 0; j < nprint; j++) dump_one(j);

  // if you intend 3 copies, check block boundaries
  if (nat_in >= 2*N0) {
    fprintf(stderr, "[iapbs] Block boundary samples (expect copies at ~0, N0, 2*N0):\n");
    dump_one(0);
    dump_one(std::min(N0-1, nat_in-1));
    dump_one(std::min(N0,   nat_in-1));
    dump_one(std::min(2*N0, nat_in-1));
    dump_one(std::min(2*N0+std::min(5, N0-1), nat_in-1));
  }

  fflush(stderr);
}

// ---- request in-memory grid export ----
double apbsgrid_meta[13] = {0.0};
//apbsgrid_meta[0] = 3;  // request 3 grid datasets
//double **apbsgrid = nullptr;


const int nx_req = dime[0];
const int ny_req = dime[1];
const int nz_req = dime[2];
const int ngrid_req = nx_req * ny_req * nz_req;

std::vector<double> gradx_buf(ngrid_req, 0.0);
std::vector<double> grady_buf(ngrid_req, 0.0);
std::vector<double> gradz_buf(ngrid_req, 0.0);

double *apbsgrid[3] = {nullptr, nullptr, nullptr};

if (i_param[25] || i_param[26] || i_param[27]) {
  apbsgrid[0] = gradx_buf.data();
  apbsgrid[1] = grady_buf.data();
  apbsgrid[2] = gradz_buf.data();
}

// NO returned APBS grids in this test
//double apbsgrid_meta[13] = {0.0};
//double **apbsgrid = nullptr;   // if grids are OFF, keep this nullptr

int w11_save = i_param[11];
int w12_save = i_param[12];
int w13_save = i_param[13];
int w14_save = i_param[14];
int w15_save = i_param[15];
int w16_save = i_param[16];
int w25_save = i_param[25];
int w26_save = i_param[26];
int w27_save = i_param[27];


/* keep old write outputs off if you want */
/*i_param[11] = 0;
i_param[12] = 0;
i_param[13] = 0;
i_param[14] = 0;
i_param[15] = 0;
i_param[16] = 0;

/* use the input flags, do NOT force to 1 */
i_param[25] = w25_save;
i_param[26] = w26_save;
i_param[27] = w27_save;

/* request returned grids only if at least one grad is requested */
apbsgrid_meta[0] = (i_param[25] || i_param[26] || i_param[27]) ? 3 : 0;


// disable all old write outputs
//i_param[11] = 0;
//i_param[12] = 0;
//i_param[13] = 0;
//i_param[14] = 0;
//i_param[15] = 0;
//i_param[16] = 0;

// disable gradx/grady/gradz returned grids
//i_param[25] = 1;   // CHANGE TO 1 to request gradx again
//i_param[26] = 1;   // CHANGE TO 1 to request grady again
//i_param[27] = 1;   // CHANGE TO 1 to request gradz again

//apbsgrid_meta[0] = 3;   // CHANGE TO 3 when you want 3 returned grids again




// --- SAVE params we may temporarily modify around APBS call ---
double pdie_save = r_param[0];
double sdie_save = r_param[1];

int nIons_save = i_param[21];
std::vector<double> ionq_save(nIons_save), ionc_save(nIons_save), ionr_save(nIons_save);
for (int k = 0; k < nIons_save; k++) {
  ionq_save[k] = ionq_full[k];
  ionc_save[k] = ionc_full[k];
  ionr_save[k] = ionr_full[k];
}

int apol_force_save = i_param[19];
int apol_eng_save   = i_param[20];


// -----------------------------------------------------------------------------
// Generate custom dielectric maps if use_diel == 1.
// This writes:
//   iapbs-dielx.dx
//   iapbs-diely.dx
//   iapbs-dielz.dx
//
// APBS expects dielectric maps shifted by half a grid spacing in x/y/z.
// -----------------------------------------------------------------------------
if (i_param[24] == 1) {
  

  iapbs_load_eps_profile_("epsilon_of_r.dat");
  const int diel_pad = 2;

  // APBS solve-grid dimensions
  const int solve_dimx = dime[0];
  const int solve_dimy = dime[1];
  const int solve_dimz = dime[2];
  

  if (solve_dimx < 2 || solve_dimy < 2 || solve_dimz < 2) {
  error->all(FLERR, "fix iapbs: invalid APBS grid dimensions for dielectric map");
  }
  /*const int map_dimx = dime[0];
  const int map_dimy = dime[1];
  const int map_dimz = dime[2];

  if (map_dimx < 2 || map_dimy < 2 || map_dimz < 2) {
    error->all(FLERR, "fix iapbs: invalid dielectric map dimensions");
  }*/

  // Use the FINAL runtime APBS fine-grid geometry.
  // This must be after fcenter[] has been updated to the current pair midpoint.
  const double map_lenx = fglen[0];
  const double map_leny = fglen[1];
  const double map_lenz = fglen[2];

  const double map_centx = fcenter[0];
  const double map_centy = fcenter[1];
  const double map_centz = fcenter[2];
  

  // Use the same grid spacing as the APBS fine grid.
  const double map_dx = fglen[0] / double(solve_dimx - 1);
  const double map_dy = fglen[1] / double(solve_dimy - 1);
  const double map_dz = fglen[2] / double(solve_dimz - 1);



  /*const double map_dx = map_lenx / double(map_dimx - 1);
  const double map_dy = map_leny / double(map_dimy - 1);
  const double map_dz = map_lenz / double(map_dimz - 1);*/

  /*const double map_xlo = map_centx - 0.5 * map_lenx;
  const double map_ylo = map_centy - 0.5 * map_leny;
  const double map_zlo = map_centz - 0.5 * map_lenz;*/
  

  // Start the unshifted scalar grid diel_pad cells before the APBS fine grid.
  const double map_xlo = map_centx - 0.5 * fglen[0] - diel_pad * map_dx;
  const double map_ylo = map_centy - 0.5 * fglen[1] - diel_pad * map_dy;
  const double map_zlo = map_centz - 0.5 * fglen[2] - diel_pad * map_dz;


  // Use current DNA COMs after your min-image/compactification block.
  const double map_dna1_x = c1x;
  const double map_dna1_y = c1y;

  const double map_dna2_x = c2x;
  const double map_dna2_y = c2y;

  // Write a larger dielectric map than the APBS solve grid.
  const int map_dimx = solve_dimx + 2 * diel_pad;
  const int map_dimy = solve_dimy + 2 * diel_pad;
  const int map_dimz = solve_dimz + 2 * diel_pad;

  const double padded_lenx = map_dx * double(map_dimx - 1);
  const double padded_leny = map_dy * double(map_dimy - 1);
  const double padded_lenz = map_dz * double(map_dimz - 1);

  const int map_total = map_dimx * map_dimy * map_dimz;

  std::vector<double> map_dielx(map_total, 78.4);
  std::vector<double> map_diely(map_total, 78.4);
  std::vector<double> map_dielz(map_total, 78.4);

  for (int map_i = 0; map_i < map_dimx; map_i++) {
    for (int map_j = 0; map_j < map_dimy; map_j++) {
      for (int map_k = 0; map_k < map_dimz; map_k++) {

        // z-fastest ordering: index = (i,j,k), k fastest
        const int map_idx = (map_i * map_dimy + map_j) * map_dimz + map_k;

        // ------------------------------------------------------------
        // dielx: shifted by +1/2 grid spacing in x
        // ------------------------------------------------------------
        {
          const double map_x = map_xlo + (double(map_i) + 0.5) * map_dx;
          const double map_y = map_ylo + double(map_j) * map_dy;

          map_dielx[map_idx] =
            iapbs_eps_two_dna_xy_(map_x, map_y,
                                  map_dna1_x, map_dna1_y,
                                  map_dna2_x, map_dna2_y);
        }

        // ------------------------------------------------------------
        // diely: shifted by +1/2 grid spacing in y
        // ------------------------------------------------------------
        {
          const double map_x = map_xlo + double(map_i) * map_dx;
          const double map_y = map_ylo + (double(map_j) + 0.5) * map_dy;

          map_diely[map_idx] =
            iapbs_eps_two_dna_xy_(map_x, map_y,
                                  map_dna1_x, map_dna1_y,
                                  map_dna2_x, map_dna2_y);
        }

        // ------------------------------------------------------------
        // dielz: shifted by +1/2 grid spacing in z
        //
        // In this first model epsilon depends only on x,y because DNA
        // is treated as an axis along z. Still, the DX origin for dielz
        // is shifted in z when the file is written.
        // ------------------------------------------------------------
        {
          const double map_x = map_xlo + double(map_i) * map_dx;
          const double map_y = map_ylo + double(map_j) * map_dy;

          map_dielz[map_idx] =
            iapbs_eps_two_dna_xy_(map_x, map_y,
                                  map_dna1_x, map_dna1_y,
                                  map_dna2_x, map_dna2_y);
        }
      }
    }
  }

  iapbs_write_dx_scalar_("iapbs-dielx.dx",
                         map_dimx, map_dimy, map_dimz,
                         map_xlo + 0.5 * map_dx,
                         map_ylo,
                         map_zlo,
                         map_dx, map_dy, map_dz,
                         map_dielx);

  iapbs_write_dx_scalar_("iapbs-diely.dx",
                         map_dimx, map_dimy, map_dimz,
                         map_xlo,
                         map_ylo + 0.5 * map_dy,
                         map_zlo,
                         map_dx, map_dy, map_dz,
                         map_diely);

  iapbs_write_dx_scalar_("iapbs-dielz.dx",
                         map_dimx, map_dimy, map_dimz,
                         map_xlo,
                         map_ylo,
                         map_zlo + 0.5 * map_dz,
                         map_dx, map_dy, map_dz,
                         map_dielz);

  if (comm->me == 0) {
  std::fprintf(stderr,
    "[iapbs-map] wrote dielectric maps because use_diel=1\n"
    "[iapbs-map] dim=(%d %d %d)\n"
    "[iapbs-map] fcenter=(%.8f %.8f %.8f)\n"
    "[iapbs-map] fglen_solve=(%.8f %.8f %.8f)\n"
    "[iapbs-map] map_len_padded=(%.8f %.8f %.8f)\n"
    "[iapbs-map] h=(%.8f %.8f %.8f)\n"
    "[iapbs-map] origin_unshifted=(%.8f %.8f %.8f)\n"
    "[iapbs-map] dna1_xy=(%.8f %.8f) dna2_xy=(%.8f %.8f)\n",
    map_dimx, map_dimy, map_dimz,
    map_centx, map_centy, map_centz,
    map_lenx, map_leny, map_lenz,
    padded_lenx, padded_leny, padded_lenz,
    map_dx, map_dy, map_dz,
    map_xlo, map_ylo, map_zlo,
    map_dna1_x, map_dna1_y,
    map_dna2_x, map_dna2_y);

  std::fflush(stderr);
}
}






// parse meta, copy grids, etc...

  int rc = apbsdrv_(
    &nat_in,
    ax.data(), ay.data(), az.data(),
    arad.data(), aq.data(),
    r_param, i_param,
    grid, dime, pdime,
    glen, center,
    cglen, fglen,
    ccenter, fcenter,
    &ofrac, &dbg,
    ionq_full, ionc_full, ionr_full,
    esEnergy, npEnergy,
    apbsdx.data(), apbsdy.data(), apbsdz.data(),
    apbsqfx.data(), apbsqfy.data(), apbsqfz.data(),
    apbsibx.data(), apbsiby.data(), apbsibz.data(),
    apbsnpx.data(), apbsnpy.data(), apbsnpz.data(),
    apbsdbx.data(), apbsdby.data(), apbsdbz.data(),
    apbsgrid_meta, apbsgrid
  );
 
if (rc != 0) {
  fprintf(stderr, "[iapbs] apbsdrv_ failed with rc=%d\n", rc);
  error->all(FLERR, "fix iapbs: apbsdrv_ failed");
}

fprintf(stderr, "[iapbs] returned grid count meta0 = %.17g\n", apbsgrid_meta[0]);

if (apbsgrid_meta[0] > 0.0 && apbsgrid) {
  fprintf(stderr, "[iapbs] grid dims = %.17g %.17g %.17g\n",
          apbsgrid_meta[1], apbsgrid_meta[2], apbsgrid_meta[3]);
  fprintf(stderr, "[iapbs] apbsgrid ptrs: %p %p %p\n",
          (void *) apbsgrid[0], (void *) apbsgrid[1], (void *) apbsgrid[2]);
} else {
  fprintf(stderr, "[iapbs] returned field grids disabled for this run\n");
}

if (comm->me == 0) {
  fprintf(stderr, "\n[iapbs] raw APBS force components on middle copy\n");
  for (int k = 0; k < N0; k++) {
    //int k1 = 1 * N0 + k;
    const int k1 = mid_copy * N0 + k;
    fprintf(stderr,
      "[iapbs] k=%d mol=%lld q=%g "
      "qf=(%.6e %.6e %.6e) "
      "ib=(%.6e %.6e %.6e) "
      "db=(%.6e %.6e %.6e) "
      "tot=(%.6e %.6e %.6e)\n",
      k,
      (long long) llround(mol0d[k]),
      q0[k],
      apbsqfx[k1], apbsqfy[k1], apbsqfz[k1],
      apbsibx[k1], apbsiby[k1], apbsibz[k1],
      apbsdbx[k1], apbsdby[k1], apbsdbz[k1],
      apbsdx[k1],  apbsdy[k1],  apbsdz[k1]);
  }
  fflush(stderr);
}

i_param[11] = w11_save;
i_param[12] = w12_save;
i_param[13] = w13_save;
i_param[14] = w14_save;
i_param[15] = w15_save;
i_param[16] = w16_save;
i_param[25] = w25_save;
i_param[26] = w26_save;
i_param[27] = w27_save;

// Handle returned field grids only if they were actually requested and returned
if (apbsgrid && apbsgrid_meta[0] > 0.0) {

  if (!apbsgrid[0] || !apbsgrid[1] || !apbsgrid[2]) {
    error->all(FLERR, "fix iapbs: APBS returned null field-grid pointer");
  }

  int nx = (int) llround(apbsgrid_meta[1]); if (nx <= 0) nx = nx_req;
  int ny = (int) llround(apbsgrid_meta[2]); if (ny <= 0) ny = ny_req;
  int nz = (int) llround(apbsgrid_meta[3]); if (nz <= 0) nz = nz_req;

  double hx = apbsgrid_meta[4];
  double hy = apbsgrid_meta[5];
  double hz = apbsgrid_meta[6];

  if (hx == 0.0) hx = glen[0] / (double)(nx - 1);
  if (hy == 0.0) hy = glen[1] / (double)(ny - 1);
  if (hz == 0.0) hz = glen[2] / (double)(nz - 1);

  double minx = apbsgrid_meta[10];
  double miny = apbsgrid_meta[11];
  double minz = apbsgrid_meta[12];

  if (minx == 0.0 && miny == 0.0 && minz == 0.0) {
    minx = center[0] - 0.5 * glen[0];
    miny = center[1] - 0.5 * glen[1];
    minz = center[2] - 0.5 * glen[2];
  }

  pb_nx = nx; pb_ny = ny; pb_nz = nz;
  pb_h[0] = hx; pb_h[1] = hy; pb_h[2] = hz;
  pb_origin[0] = minx; pb_origin[1] = miny; pb_origin[2] = minz;

  const int ngrid = nx * ny * nz;

  pb_Ex.assign(apbsgrid[0], apbsgrid[0] + ngrid);
  pb_Ey.assign(apbsgrid[1], apbsgrid[1] + ngrid);
  pb_Ez.assign(apbsgrid[2], apbsgrid[2] + ngrid);

  pb_grid_version++;
  pb_grid_timestep = update->ntimestep;

  fprintf(stderr,
          "[iapbs] stored field grids: nx=%d ny=%d nz=%d size=%d version=%d step=%lld\n",
          pb_nx, pb_ny, pb_nz, ngrid, pb_grid_version,
          (long long) pb_grid_timestep);

} else {
  fprintf(stderr, "[iapbs] skipping field-grid storage (disabled for this run)\n");
}

//memory->sfree(gridbuf);

  // --- apply force back to LAMMPS atoms (use the ORIGINAL copy block = 1) ---
  // Here you choose total force components:
  // apbsdx/dy/dz is "Total electrostatic force per atom"
  // If you want full PB+boundary+osmotic components, you’ll later choose sums.
  
 std::vector<double> Fx0_org(N0, 0.0), Fy0_org(N0, 0.0), Fz0_org(N0, 0.0);
 std::vector<double> Fx0_apol(N0, 0.0), Fy0_apol(N0, 0.0), Fz0_apol(N0, 0.0);
// middle copy forces -> global id slots
for (int k = 0; k < N0; k++) {
  //int k1 = 1*N0 + k;
  const int k1 = mid_copy * N0 + k;
  Fx0_org[k] = apbsdbx[k1]+ apbsibx[k1] ;//+ apbsqfx[k1];// +
  Fy0_org[k] = apbsdby[k1] + apbsiby[k1] ;//+apbsqfy[k1];// +
  Fz0_org[k] = apbsdbz[k1] + apbsibz[k1] ;//+ apbsqfz[k1] ;// +
  
}


double ib_sum = 0.0;
double ib_max = -1.0;
int kib_max = -1;

for (int k = 0; k < N0; k++) {
  //int k1 = 1 * N0 + k;
  const int k1 = mid_copy * N0 + k;

  double ibx = apbsibx[k1];
  double iby = apbsiby[k1];
  double ibz = apbsibz[k1];
  double ibn = sqrt(ibx*ibx + iby*iby + ibz*ibz);

  ib_sum += ibn;

  if (ibn > ib_max) {
    ib_max = ibn;
    kib_max = k;
  }
}

double ib_avg = (N0 > 0) ? ib_sum / N0 : 0.0;


const double ib_reject_factor = 10.0;      // ratio threshold
const double ib_abs_reject   = 1000.0;     // absolute threshold, tune this
bool reject_pb_step = false;

double ib_ratio = (ib_avg > 0.0) ? ib_max / ib_avg : 0.0;

if (ib_avg > 0.0 &&
    ib_ratio > ib_reject_factor &&
    ib_max   > ib_abs_reject) {
  reject_pb_step = true;
}

if (comm->me == 0) {
  fprintf(stderr,
    "[iapbs] IB-check: avg=%g max=%g ratio=%g abs_thr=%g reject=%d\n",
    ib_avg, ib_max, ib_ratio, ib_abs_reject, (int)reject_pb_step);

  if (reject_pb_step && kib_max >= 0) {
    //int k1 = 1 * N0 + kib_max;
    const int k1 = mid_copy * N0 + kib_max;
    fprintf(stderr,
      "[iapbs] REJECTING PB update: worst IB atom k=%d mol=%lld q=%g r=%g "
      "pos=(%g,%g,%g) ib=(%.6e %.6e %.6e)\n",
      kib_max,
      (long long) llround(mol0d[kib_max]),
      q0[kib_max], r0[kib_max],
      x0[kib_max], y0[kib_max], z0[kib_max],
      apbsibx[k1], apbsiby[k1], apbsibz[k1]);
    fflush(stderr);
  }
}



if (comm->me == 0) {
  fprintf(stderr,
    "[iapbs] IB-check: avg=%g max=%g ratio=%g reject=%d\n",
    ib_avg, ib_max, (ib_avg > 0.0 ? ib_max / ib_avg : 0.0), (int)reject_pb_step);

  if (reject_pb_step && kib_max >= 0) {
    //int k1 = 1 * N0 + kib_max;
    const int k1 = mid_copy * N0 + kib_max;
    fprintf(stderr,
      "[iapbs] REJECTING PB update: worst IB atom k=%d mol=%lld q=%g r=%g "
      "pos=(%g,%g,%g) ib=(%.6e %.6e %.6e)\n",
      kib_max,
      (long long) llround(mol0d[kib_max]),
      q0[kib_max], r0[kib_max],
      x0[kib_max], y0[kib_max], z0[kib_max],
      apbsibx[k1], apbsiby[k1], apbsibz[k1]);
    fflush(stderr);
  }
}

if (comm->me == 0) {
  double fmax_pb = -1.0;
  int kmax_pb = -1;

  for (int k = 0; k < N0; k++) {
    double fx = Fx0_org[k];
    double fy = Fy0_org[k];
    double fz = Fz0_org[k];
    double fn = sqrt(fx*fx + fy*fy + fz*fz);

    if (fn > fmax_pb) {
      fmax_pb = fn;
      kmax_pb = k;
    }
  }

  if (kmax_pb >= 0) {
    //int k1 = 1 * N0 + kmax_pb;
    const int k1 = mid_copy * N0 + kmax_pb;
    fprintf(stderr,
      "[iapbs] MAX PB atom: k=%d mol=%lld q=%g r=%g pos=(%g,%g,%g) "
      "|Fpb|=%g "
      "qf=(%.6e %.6e %.6e) "
      "ib=(%.6e %.6e %.6e) "
      "db=(%.6e %.6e %.6e)\n",
      kmax_pb,
      (long long) llround(mol0d[kmax_pb]),
      q0[kmax_pb], r0[kmax_pb],
      x0[kmax_pb], y0[kmax_pb], z0[kmax_pb],
      fmax_pb,
      apbsqfx[k1], apbsqfy[k1], apbsqfz[k1],
      apbsibx[k1], apbsiby[k1], apbsibz[k1],
      apbsdbx[k1], apbsdby[k1], apbsdbz[k1]);
    fflush(stderr);
  }
}



for (int k = 0; k < N0; k++) {
  //int k1 = 1*N0 + k;
  const int k1 = mid_copy * N0 + k;
  Fx0_apol[k] = apbsnpx[k1];
  Fy0_apol[k] = apbsnpy[k1];
  Fz0_apol[k] = apbsnpz[k1]; }
  
/*r_param[1] = r_param[0];

// make zero ionic strength: nIons = 0
i_param[21] = 0;
i_param[19] = 0;
i_param[20] = 0;

// (not strictly needed if nIons=0, but safe)
for (int k=0; k<MAXION; k++) { ionq_full[k]=0.0; ionc_full[k]=0.0; ionr_full[k]=0.0; }

 int rc_ref = apbsdrv_(
    &nat_in,
    ax.data(), ay.data(), az.data(),
    arad.data(), aq.data(),
    r_param, i_param,
    grid, dime, pdime,
    glen, center,
    cglen, fglen,
    ccenter, fcenter,
    &ofrac, &dbg,
    ionq_full, ionc_full, ionr_full,
    esEnergy, npEnergy,
    apbsdx.data(), apbsdy.data(), apbsdz.data(),
    apbsqfx.data(), apbsqfy.data(), apbsqfz.data(),
    apbsibx.data(), apbsiby.data(), apbsibz.data(),
    apbsnpx.data(), apbsnpy.data(), apbsnpz.data(),
    apbsdbx.data(), apbsdby.data(), apbsdbz.data(),
    apbsgrid_meta, apbsgrid
  );
 if (comm->me == 0)
  fprintf(stderr,"[iapbs] rank0 apbsqfx[k1=1*N0]=%g\n", apbsqfx[1*N0 + 0]);
if (comm->nprocs > 1 && comm->me == 1)
  fprintf(stderr,"[iapbs] rank1 apbsqfx[k1=1*N0]=%g\n", apbsqfx[1*N0 + 0]);

 if (rc_ref != 0) {
  error->all(FLERR, "fix iapbs: apbsdrv_ returned non-zero (APBS reference call failed)");
}*/
  /*if (comm->me == 0) {
  printf("DEBUG rc=%d apbsdx0=%g apbsqfx0=%g apbsibx0=%g apbsdbx0=%g\n",
         rc, apbsdx[1*nat0], apbsqfx[1*nat0], apbsibx[1*nat0], apbsdbx[1*nat0]);
  fflush(stdout);
}
printf("apbsdx0=%.16e apbsqfx0=%.16e apbsibx0=%.16e apbsdbx0=%.16e\n",
       apbsdx[0], apbsqfx[0], apbsibx[0], apbsdbx[0]);*/


  // --- apply force back to LAMMPS atoms (use the ORIGINAL copy block = 1) ---
  // Here you choose total force components:
  // apbsdx/dy/dz is "Total electrostatic force per atom"
  // If you want full PB+boundary+osmotic components, you’ll later choose sums.
  
 

 std::vector<double> Fx0(N0, 0.0), Fy0(N0, 0.0), Fz0(N0, 0.0);
/*std::vector<double> Fx0_ref(N0, 0.0), Fy0_ref(N0, 0.0), Fz0_ref(N0, 0.0);
// middle copy forces -> global id slots
for (int k = 0; k < N0; k++) {
  int k1 = 1*N0 + k;
  Fx0_ref[k] = apbsqfx[k1];// + apbsdbx[k1] + apbsibx[k1]; //apbsqfx[k1];
  Fy0_ref[k] = apbsqfy[k1];// + apbsdby[k1] + apbsiby[k1]; //apbsqfy[k1];
  Fz0_ref[k] = apbsqfz[k1] ;//+ apbsdbz[k1] + apbsibz[k1]; //
  
}*/
// restore parameters
r_param[0] = pdie_save;
r_param[1] = sdie_save;
i_param[21] = nIons_save;
i_param[19] = apol_force_save;
i_param[20] = apol_eng_save;


for (int k=0; k<nIons_save; k++) {
  ionq_full[k]=ionq_save[k];
  ionc_full[k]=ionc_save[k];
  ionr_full[k]=ionr_save[k];
}
if (reject_pb_step) {
  for (int ii = 0; ii < nat0; ii++) {
    int i = local_index[ii];
    f[i][0] += fhold[3*i + 0];
    f[i][1] += fhold[3*i + 1];
    f[i][2] += fhold[3*i + 2];
  }
  return;
}

// restore write flags
/*i_param[11] = w11_save;
i_param[12] = w12_save;
i_param[14] = w14_save;*/
// --- Analytic Coulomb reference on the SAME 3-copy geometry as APBS ---
// Result is in LAMMPS "real" force units: kcal/mol/Angstrom
std::vector<double> Fx0_coul3(N0, 0.0), Fy0_coul3(N0, 0.0), Fz0_coul3(N0, 0.0);

// LAMMPS real-units Coulomb prefactor (kcal*A/mol/e^2)
//units real, qqrd2e is the standard Coulomb conversion constant used in LAMMPS pair styles, so the resulting force is in: kcal/mol/Å That’s why this analytic Coulomb term is already in LAMMPS force units
const double qqrd2e = force->qqrd2e;

// Use protein dielectric (reference dielectric) for Coulomb baseline
const double eps_ref = pdie_save;   // or r_param[0] after restore, but pdie_save is safest

// Optional: match LAMMPS pair_style coul/cut 30.0 if you want exact consistency
//const double rcoul = 10.0;
//const double rcoul2 = rcoul * rcoul;

const double rcoul_force  = 10.0;
const double rcoul_energy = 40.0;

const double rcoul_force2  = rcoul_force  * rcoul_force;
const double rcoul_energy2 = rcoul_energy * rcoul_energy;

// Compute force only on middle-copy atoms (k1 = 1*N0 + k)
// from ALL atoms in the 3-copy system (j = 0..3*N0-1), excluding self
//const int nat = 3*N0;

// Coulomb force on ALL 3 replica blocks
std::vector<double> Fx_all_coul3(nat, 0.0);
std::vector<double> Fy_all_coul3(nat, 0.0);
std::vector<double> Fz_all_coul3(nat, 0.0);

for (int i = 0; i < nat; i++) {
  const double xi = ax[i];
  const double yi = ay[i];
  const double zi = az[i];
  const double qi = aq[i];

  if (qi == 0.0) continue;

  double Fx = 0.0, Fy = 0.0, Fz = 0.0;

  // base atom index inside one DNA copy: 0..N0-1
  const int ibase = i % N0;

  for (int j = 0; j < nat; j++) {
    if (j == i) continue;

    // exclude self-images of the same atom across the 3 replica blocks
    if ((j % N0) == ibase) continue;

    const double qj = aq[j];
    if (qj == 0.0) continue;

    double dx = xi - ax[j];
    double dy = yi - ay[j];
    double dz = zi - az[j];

    // x,y periodic through min-image
    dx = minimg(dx, Lx);
    dy = minimg(dy, Ly);

    // z periodicity is represented explicitly by the 3 blocks
    // so do NOT minimg dz

    const double r2 = dx*dx + dy*dy + dz*dz;
    if (r2 < 1.0e-20) continue;
    if (r2 > rcoul_force2) continue;
   
    const double rinv  = 1.0 / std::sqrt(r2);
    const double rinv3 = rinv * rinv * rinv;

    const double pref = (qqrd2e * qi * qj / eps_ref) * rinv3;

    Fx += pref * dx;
    Fy += pref * dy;
    Fz += pref * dz;
  }

  Fx_all_coul3[i] = Fx;
  Fy_all_coul3[i] = Fy;
  Fz_all_coul3[i] = Fz;
}

// Extract ONLY middle-copy forces back to N0-sized arrays
for (int k = 0; k < N0; k++) {
  //const int i_mid = N0 + k;   // middle block = copy 1
  const int k1 = mid_copy * N0 + k;

  Fx0_coul3[k] = Fx_all_coul3[k1];
  Fy0_coul3[k] = Fy_all_coul3[k1];
  Fz0_coul3[k] = Fz_all_coul3[k1];
}
// -----------------------------------------------------------------------------
// Analytical Coulomb interaction energy between DNA1 and DNA2.
// This does NOT affect the force calculation.
// Units: kcal/mol, because qqrd2e is LAMMPS real-units Coulomb prefactor.
// -----------------------------------------------------------------------------

double Ecoul_inter_kcal = 0.0;

for (int ii = 0; ii < (int)dna1.size(); ii++) {
  const int i0 = dna1[ii];
  const int i  = mid_copy * N0 + i0;

  const double qi = aq[i];
  if (qi == 0.0) continue;

  for (int jj = 0; jj < (int)dna2.size(); jj++) {
    const int j0 = dna2[jj];
    const int j  = mid_copy * N0 + j0;

    const double qj = aq[j];
    if (qj == 0.0) continue;

    double dx = ax[i] - ax[j];
    double dy = ay[i] - ay[j];
    double dz = az[i] - az[j];

    // Same x/y minimum-image convention as in your Coulomb force.
    dx = minimg(dx, Lx);
    dy = minimg(dy, Ly);

    // Same z convention as your force block: do NOT minimum-image dz.
    const double r2 = dx*dx + dy*dy + dz*dz;

    if (r2 < 1.0e-20) continue;
    if (r2 > rcoul_energy2) continue;

    const double r = std::sqrt(r2);

    Ecoul_inter_kcal += qqrd2e * qi * qj / (eps_ref * r);
  }
}

if (comm->me == 0) {
  fprintf(stderr,
          "[iapbs] analytical inter-DNA Coulomb energy = %.16e kcal/mol\n",
          Ecoul_inter_kcal);
  fflush(stderr);
}

for (int k = 0; k < N0; k++) {
  //int k1 = 1*N0 + k;
  Fx0[k] = (Fx0_org[k]);//+Fx0_ref[k]);//+Fx0_apol[k];
  Fy0[k] = (Fy0_org[k]);//+Fy0_ref[k]);//+Fy0_apol[k];
  Fz0[k] = (Fz0_org[k]);//+Fz0_ref[k]);//+Fz0_apol[k];
  
}
// Also print your two candidate conversions for convenience
double T = r_param[4]; // check this index! If pb_temp is elsewhere, replace with your temp variable
double kcal_per_kJ = 1.0 / 4.184; // F kj/mol/A E kj/mol
double kcal_per_kT = 0.0019872041 * T;

fprintf(stderr,
    "[iapbs] candidate conversion factors: kJ->kcal = %.8f ; kBT->kcal (T=%.2f K) = %.8f\n\n",
    kcal_per_kJ, T, kcal_per_kT);

fflush(stderr);

for (int k = 0; k < N0; k++) {
  Fx0[k] *=  kcal_per_kJ;
  Fy0[k] *=  kcal_per_kJ;
  Fz0[k] *=  kcal_per_kJ;
}
for (int k = 0; k < N0; k++) {
  //int k1 = 1*N0 + k;
  Fx0[k] = Fx0[k]+ Fx0_coul3[k];
  Fy0[k] = Fy0[k]+ Fy0_coul3[k];
  Fz0[k] = Fz0[k]+ Fz0_coul3[k];

}

// Gather current LAMMPS forces (baseline, e.g. Coulomb) into tag-ordered arrays
std::vector<double> Fx_lmp_loc(N0, 0.0), Fy_lmp_loc(N0, 0.0), Fz_lmp_loc(N0, 0.0);
std::vector<double> Fx_lmp_all(N0, 0.0), Fy_lmp_all(N0, 0.0), Fz_lmp_all(N0, 0.0);

for (int ii = 0; ii < nat0_local; ii++) {
  int i = local_index[ii];          // local LAMMPS atom index
  int idx = atom->tag[i] - 1;       // global tag -> 0-based index in [0..N0-1]

  // Current force in LAMMPS BEFORE adding PB fix force
  Fx_lmp_loc[idx] = f[i][0];
  Fy_lmp_loc[idx] = f[i][1];
  Fz_lmp_loc[idx] = f[i][2];
}

// Sum across ranks (each atom should exist on one rank as owned atom)
MPI_Allreduce(Fx_lmp_loc.data(), Fx_lmp_all.data(), N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(Fy_lmp_loc.data(), Fy_lmp_all.data(), N0, MPI_DOUBLE, MPI_SUM, world);
MPI_Allreduce(Fz_lmp_loc.data(), Fz_lmp_all.data(), N0, MPI_DOUBLE, MPI_SUM, world);

if (comm->me == 0) {
  std::vector<long long> mol_ids;
  mol_ids.reserve(4);

  // collect unique molecule IDs present in the DNA group
  for (int k = 0; k < N0; k++) {
    long long mid = llround(mol0d[k]);
    if (mid == 0) continue;

    bool found = false;
    for (int j = 0; j < (int)mol_ids.size(); j++) {
      if (mol_ids[j] == mid) {
        found = true;
        break;
      }
    }
    if (!found) mol_ids.push_back(mid);
  }

  if ((int)mol_ids.size() == 2) {
    // -------------------------------------------------------------------------
    // 1) COMs of the two DNAs (mass-weighted, using final APBS-frame coords x0/y0/z0)
    // -------------------------------------------------------------------------
    double comx[2] = {0.0, 0.0};
    double comy[2] = {0.0, 0.0};
    double comz[2] = {0.0, 0.0};
    double mt[2]   = {0.0, 0.0};

    for (int im = 0; im < 2; im++) {
      const long long mid = mol_ids[im];

      for (int k = 0; k < N0; k++) {
        const long long mk = llround(mol0d[k]);
        if (mk != mid) continue;

        mt[im]   += m0[k];
        comx[im] += m0[k] * x0[k];
        comy[im] += m0[k] * y0[k];
        comz[im] += m0[k] * z0[k];
      }

      if (mt[im] <= 0.0 || !std::isfinite(mt[im])) {
        error->all(FLERR, "fix iapbs: invalid DNA mass while computing PMF COM");
      }

      comx[im] /= mt[im];
      comy[im] /= mt[im];
      comz[im] /= mt[im];

      if (!std::isfinite(comx[im]) || !std::isfinite(comy[im]) || !std::isfinite(comz[im])) {
        error->all(FLERR, "fix iapbs: NaN/Inf in DNA COM for PMF output");
      }
    }

    // -------------------------------------------------------------------------
    // 2) COM-to-COM vector and unit vector
    // -------------------------------------------------------------------------
    const double dx = comx[1] - comx[0];
    const double dy = comy[1] - comy[0];
    const double dz = comz[1] - comz[0];
    const double r  = std::sqrt(dx*dx + dy*dy + dz*dz);

    double ex = 0.0, ey = 0.0, ez = 0.0;
    if (r > 0.0) {
      ex = dx / r;
      ey = dy / r;
      ez = dz / r;
    }

    // -------------------------------------------------------------------------
    // 3) Net force on each DNA from the FINAL force arrays Fx0/Fy0/Fz0
    // -------------------------------------------------------------------------
    double F1x = 0.0, F1y = 0.0, F1z = 0.0;
    double F2x = 0.0, F2y = 0.0, F2z = 0.0;

    for (int k = 0; k < N0; k++) {
      const long long mk = llround(mol0d[k]);

      if (mk == mol_ids[0]) {
        F1x += Fx0[k];
        F1y += Fy0[k];
        F1z += Fz0[k];
      } else if (mk == mol_ids[1]) {
        F2x += Fx0[k];
        F2y += Fy0[k];
        F2z += Fz0[k];
      }
    }

    // -------------------------------------------------------------------------
    // 4) Project net forces onto the COM-COM direction
    // -------------------------------------------------------------------------
    const double Fproj1 = F1x*ex + F1y*ey + F1z*ez;
    const double Fproj2 = F2x*ex + F2y*ey + F2z*ez;

    // -------------------------------------------------------------------------
    // 5) Screen output
    // -------------------------------------------------------------------------
    fprintf(stderr,
      "\n[iapbs_pmf] step=%lld\n"
      "[iapbs_pmf] COM1=(%.10f %.10f %.10f)  COM2=(%.10f %.10f %.10f)  R=%.10f\n"
      "[iapbs_pmf] e12=(%.10f %.10f %.10f)\n"
      "[iapbs_pmf] F1=(%.10f %.10f %.10f)  F2=(%.10f %.10f %.10f)\n"
      "[iapbs_pmf] Fproj1=%.10f  Fproj2=%.10f\n",
      (long long) update->ntimestep,
      comx[0], comy[0], comz[0],
      comx[1], comy[1], comz[1], r,
      ex, ey, ez,
      F1x, F1y, F1z,
      F2x, F2y, F2z,
      Fproj1, Fproj2);
    fflush(stderr);

    // -------------------------------------------------------------------------
    // 6) File output
    // -------------------------------------------------------------------------
    if (pmf_fp) {
  const double totalEnergy0 = esEnergy[0] + npEnergy[0];

  fprintf(pmf_fp,
  "%lld %.10f %d %d %d %d %d "
  "%.16e %.16e %.16e %.16e "
  "%.10f %.10f "
  "%.10f %.10f %.10f "
  "%.10f %.10f %.10f "
  "%.10f %.10f %.10f %.10f\n",
  (long long) update->ntimestep,
  r,
  i_param[24],
  i_param[23],
  i_param[14],
  i_param[9],
  i_param[10],
  esEnergy[0],
  npEnergy[0],
  totalEnergy0,
  Ecoul_inter_kcal,
  Fproj1,
  Fproj2,
  F1x, F1y, F1z,
  F2x, F2y, F2z,
  comx[0], comy[0],
  comx[1], comy[1]);

  fflush(pmf_fp);
}
  } else {
    fprintf(stderr,
      "[iapbs_pmf] WARNING: expected 2 molecule IDs in DNA group, found %d\n",
      (int) mol_ids.size());
    fflush(stderr);
  }
}
        
      /*  Frx += Fx0_ref[k]*kcal_per_kJ;
        Fry += Fy0_ref[k]*kcal_per_kJ;
        Frz += Fz0_ref[k]*kcal_per_kJ;
        
        Fdeltax += Fx0_org[k]*kcal_per_kJ-Fx0_ref[k]*kcal_per_kJ;
        Fdeltay += Fy0_org[k]*kcal_per_kJ-Fy0_ref[k]*kcal_per_kJ;
        Fdeltaz += Fz0_org[k]*kcal_per_kJ-Fz0_ref[k]*kcal_per_kJ;
        
        Ffinalx += (Fx0_ref[k]*kcal_per_kJ-Fx0_org[k]*kcal_per_kJ)+Fx0_coul3[k];
        Ffinaly += (Fy0_ref[k]*kcal_per_kJ-Fy0_org[k]*kcal_per_kJ)+Fy0_coul3[k];
        Ffinalz += (Fz0_ref[k]*kcal_per_kJ-Fz0_org[k]*kcal_per_kJ)+Fz0_coul3[k];*/
        
      

   /*   double nA = sqrt(Fax*Fax + Fay*Fay + Faz*Faz);
      double nL = sqrt(Flx*Flx + Fly*Fly + Flz*Flz);
      double nR = sqrt(Frx*Frx + Fry*Fry + Frz*Frz);
      double ndelta = sqrt(Fdeltax*Fdeltax + Fdeltay*Fdeltay + Fdeltaz*Fdeltaz);
      double nfinal = sqrt(Ffinalx*Ffinalx + Ffinaly*Ffinaly + Ffinalz*Ffinalz);
      // Projection onto COM axis:
      // For molecule 1, repulsion means force points opposite +e12 (negative projection)
      // For molecule 2, repulsion means force points along +e12 (positive projection)
      double pA = Fax*ex + Fay*ey + Faz*ez;
      double pL = Flx*ex + Fly*ey + Flz*ez;
      double pR = Frx*ex + Fry*ey + Frz*ez;
      double pdelta = Fdeltax*ex + Fdeltay*ey + Fdeltaz*ez;
      double pfinal = Ffinalx*ex + Ffinaly*ey + Ffinalz*ez;
      // Suggested scale if APBS raw -> LAMMPS units
      double scale = (nA > 1e-30) ? (nL / nA) : 0.0;

     fprintf(stderr,
  "[iapbs] mol=%lld  "
  "APBSorg_raw=(%.6e %.6e %.6e) |A|=%.6e proj=%.6e   "
  "APBSref_raw=(%.6e %.6e %.6e) |R|=%.6e proj=%.6e   "
  "APBSdelta_raw=(%.6e %.6e %.6e) |D|=%.6e proj=%.6e   "
  "Coul3=(%.6e %.6e %.6e) |L|=%.6e proj=%.6e   "
  "Final=(%.6e %.6e %.6e) |F|=%.6e proj=%.6e   "
  "scale(L/A)=%.6e\n",
  mid,
  Fax, Fay, Faz, nA, pA,
  Frx, Fry, Frz, nR, pR,
  Fdeltax, Fdeltay, Fdeltaz, ndelta, pdelta,
  Flx, Fly, Flz, nL, pL,
  Ffinalx, Ffinaly, Ffinalz, nfinal, pfinal,
  scale
);*/
    

   
   /*else {
    fprintf(stderr, "[iapbs] calibration debug skipped: found %d molecule IDs (expected 2)\n",
            (int)mol_ids.size());
    fflush(stderr);
  }*/


// 3) apply corrected forces to local atoms
for (int ii = 0; ii < nat0_local; ii++) {
  int i = local_index[ii];
  int idx = atom->tag[i] - 1;

  double Fx = Fx0[idx];// - Favx;
  double Fy = Fy0[idx];// - Favy;
  double Fz = Fz0[idx];// - Favz;

  fhold[3*i + 0] = Fx;
  fhold[3*i + 1] = Fy;
  fhold[3*i + 2] = Fz;
  //cout<<f[i][0]<<f[i][1]<<f[i][2]<<i<<endl;
  

  f[i][0] += Fx; 
  f[i][1] += Fy;
  f[i][2] += Fz;
  //cout<<f[i][0]<<f[i][1]<<f[i][2]<<i<<endl;
}


  // optional: you can accumulate fsum[] etc later, once we confirm units

// --- DEBUG: torque per molecule around its own COM ---
if (comm->me == 0) {
  // collect unique molecule IDs present in mol0d
  std::vector<long long> mol_ids;
  for (int k = 0; k < N0; k++) {
    long long mid = llround(mol0d[k]);   // convert from debug double -> integer ID
    if (mid == 0) continue;              // skip unset IDs (optional but useful)

    bool found = false;
    for (int j = 0; j < (int)mol_ids.size(); j++) {
      if (mol_ids[j] == mid) { found = true; break; }
    }
    if (!found) mol_ids.push_back(mid);
  }

  fprintf(stderr, "[iapbs] step %lld torque diagnostics (per molecule)\n",
          (long long)update->ntimestep);

  fprintf(stderr, "[iapbs] unique mol ids:");
  for (int j = 0; j < (int)mol_ids.size(); j++) {
    fprintf(stderr, " %lld", mol_ids[j]);
  }
  fprintf(stderr, "\n");

  for (int im = 0; im < (int)mol_ids.size(); im++) {
    long long mid = mol_ids[im];

    // COM of this molecule (mass-weighted)
    double mt = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    for (int k = 0; k < N0; k++) {
      long long mk = llround(mol0d[k]);
      if (mk != mid) continue;

      mt += m0[k];
      cx += m0[k] * x0[k];
      cy += m0[k] * y0[k];
      cz += m0[k] * z0[k];
    }

    if (mt <= 0.0) continue;

    cx /= mt; cy /= mt; cz /= mt;

    // Net force and torque around this molecule COM
    double Fx_sum = 0.0, Fy_sum = 0.0, Fz_sum = 0.0;
    double Tx = 0.0, Ty = 0.0, Tz = 0.0;

    for (int k = 0; k < N0; k++) {
      long long mk = llround(mol0d[k]);
      if (mk != mid) continue;

      double rx = x0[k] - cx;
      double ry = y0[k] - cy;
      double rz = z0[k] - cz;

      double Fx = Fx0[k];
      double Fy = Fy0[k];
      double Fz = Fz0[k];

      Fx_sum += Fx;
      Fy_sum += Fy;
      Fz_sum += Fz;

      // torque = r x F
      Tx += ry*Fz - rz*Fy;
      Ty += rz*Fx - rx*Fz;
      Tz += rx*Fy - ry*Fx;
    }

    fprintf(stderr,
      "  mol=%lld  COM=(%.6f %.6f %.6f)  "
      "F=(%.6e %.6e %.6e)  T=(%.6e %.6e %.6e)\n",
      mid, cx, cy, cz, Fx_sum, Fy_sum, Fz_sum, Tx, Ty, Tz);
  }

  fflush(stderr);
}
}


/* ---------------------------------------------------------------------- */

void FixIapbs::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixIapbs::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   potential energy of added force
------------------------------------------------------------------------- */

double FixIapbs::compute_scalar()
{
  // only sum across procs one time

  if (force_flag == 0) {
    //MPI_Allreduce(foriginal,foriginal_all,4,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(fsum,fsum_all,4,MPI_DOUBLE,MPI_SUM,world);
    force_flag = 1;
  }
  return fsum_all[0];
}

/* ----------------------------------------------------------------------
   return components of total force on fix group before force was changed
------------------------------------------------------------------------- */

double FixIapbs::compute_vector(int n)
{
  // only sum across procs one time

  if (force_flag == 0) {
    //MPI_Allreduce(foriginal,foriginal_all,4,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(fsum,fsum_all,4,MPI_DOUBLE,MPI_SUM,world);
    force_flag = 1;
  }
  return fsum_all[n+1];
}

/* ----------------------------------------------------------------------
   memory usage of local atom-based array
------------------------------------------------------------------------- */

double FixIapbs::memory_usage()
{
  double bytes = 0.0;
  //if (varflag == ATOM) bytes = maxatom*4 * sizeof(double);
  bytes = atom->nmax * 3 * sizeof(double);
  return bytes;
}
