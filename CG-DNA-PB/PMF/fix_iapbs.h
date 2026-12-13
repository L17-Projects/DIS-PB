#ifdef FIX_CLASS
// clang-format off
FixStyle(iapbs,FixIapbs);
// clang-format on
#else

#ifndef LMP_FIX_IAPBS_H
#define LMP_FIX_IAPBS_H

#include "fix.h"
#include <vector>

namespace LAMMPS_NS {

class FixIapbs : public Fix {
 public:
  FixIapbs(class LAMMPS *, int, char **);
  ~FixIapbs() override;

  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void post_force_respa(int, int, int) override;
  void min_post_force(int) override;
  double memory_usage() override;
  double compute_scalar() override;
  double compute_vector(int) override;

  enum { NONE, CONSTANT, EQUAL, ATOM };

  // ---------------------------------------------------------------------------
  // PB grid access for other fixes
  // ---------------------------------------------------------------------------
  int get_grid_version() const { return pb_grid_version; }
  bigint get_grid_timestep() const { return pb_grid_timestep; }
  void get_dna_coms(double com1[3], double com2[3]) const; 

  bool grid_ready() const {
    const int n = pb_nx * pb_ny * pb_nz;
    return (pb_nx > 0 && pb_ny > 0 && pb_nz > 0 &&
            static_cast<int>(pb_Ex.size()) == n &&
            static_cast<int>(pb_Ey.size()) == n &&
            static_cast<int>(pb_Ez.size()) == n);
  }

  void get_grid_meta(int &nx, int &ny, int &nz,
                     double origin[3], double h[3]) const {
    nx = pb_nx;
    ny = pb_ny;
    nz = pb_nz;
    origin[0] = pb_origin[0];
    origin[1] = pb_origin[1];
    origin[2] = pb_origin[2];
    h[0] = pb_h[0];
    h[1] = pb_h[1];
    h[2] = pb_h[2];
  }

  const double *Ex_ptr() const { return pb_Ex.data(); }
  const double *Ey_ptr() const { return pb_Ey.data(); }
  const double *Ez_ptr() const { return pb_Ez.data(); }
  



 protected:
  // ---------------------------------------------------------------------------
  // existing fix state
  // ---------------------------------------------------------------------------
  double xvalue, yvalue, zvalue;
  int varflag, iregion;

  double fsum[4], fsum_all[4];
  int force_flag;
  int ilevel_respa;
  int maxatom, maxatom_energy;
  FILE *diag_fp;
  FILE *pmf_fp;

  double r_param[9];
  int    i_param[28];

  double grid[3];
  int    dime[3];
  int    pdime[3];
  double glen[3];
  double center[3];
  double cglen[3];
  double fglen[3];
  double ccenter[3];
  double fcenter[3];
  double ofrac;
  int    dbg;

  // ions
  double ionq[3];
  double ionc[3];
  double ionr[3];

  // radii per LAMMPS type
  double type_radius[5];

  int nevery;
  double *fhold = nullptr;

  double center_old[3];
  int center_initialized;
  int center_update_mode;
  double center_thresh;
  double center_alpha;

  // ---------------------------------------------------------------------------
  // stored PB grid metadata
  // ---------------------------------------------------------------------------
  int pb_nx = 0;
  int pb_ny = 0;
  int pb_nz = 0;

  // physical location of grid node (0,0,0)
  double pb_origin[3] = {0.0, 0.0, 0.0};

  // spacing along x,y,z
  double pb_h[3] = {0.0, 0.0, 0.0};

  // persistent stored grids
  
  std::vector<double> pb_Ex;
  std::vector<double> pb_Ey;
  std::vector<double> pb_Ez;

  double pb_com1[3];
  double pb_com2[3];

  // increments whenever PB grid is refreshed
  int pb_grid_version = 0;

  // MD timestep at which the current grid was built
  bigint pb_grid_timestep = -1;

  inline int grid_index(int i, int j, int k) const {
    return (k * pb_ny + j) * pb_nx + i;
  }
};

}    // namespace LAMMPS_NS

#endif
#endif