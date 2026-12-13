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

#include "fix_addforce_PB.h"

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
#include "group.h"
#include "utils.h"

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


using namespace LAMMPS_NS;
using namespace FixConst;

//enum{NONE,CONSTANT,EQUAL,ATOM};

/* ---------------------------------------------------------------------- */

FixAddForceForce::FixAddForceForce(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  //if (narg < 6) error->all(FLERR,"Illegal fix addforce command");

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

  
  
  //elecfield_y = arg[5]; this is for reading the electric field grid file name from the input scrip
  //elecfield_x = arg[4];
  //elecfield_z = arg[6];
  /*sx_Com = arg[7];
  sy_Com = arg[8];
  sz_Com = arg[9];*/
  
  //sE_unit_kcal = arg[7];
 
  /*int idx_dna1 = 4;  // example: depends on your exact argument order
  int idx_dna2 = 5;

  int ig1 = group->find(arg[idx_dna1]);
  int ig2 = group->find(arg[idx_dna2]);

  if (ig1 < 0 || ig2 < 0)
    error->all(FLERR, "fix addforce/PB: unknown DNA group name");

  groupbit_dna1 = group->bitmask[ig1];
  groupbit_dna2 = group->bitmask[ig2];*/

 

  force_flag = 0;
 
  fsum[0] = fsum[1] = fsum[2] = fsum[3] = 0.0;
  maxatom = atom->nmax; // v org  maxatom = 1;
  maxatom_energy = 0;
  pbfix_id = utils::strdup(arg[4]);
  sE_unit_kcal = utils::strdup(arg[5]);
  
  fprintf(stderr,
  "[addforce_PB] arg4='%s' arg5='%s' arg6='%s'\n",
  arg[4], arg[5], (narg > 6 ? arg[6] : "NONE"));
  fflush(stderr);

  fprintf(stderr,
  "[addforce_PB] pbfix_id='%s' sE_unit_kcal='%s'\n",
  pbfix_id, sE_unit_kcal);
fflush(stderr);

}

/* ---------------------------------------------------------------------- */

FixAddForceForce::~FixAddForceForce()

  {
  if (copymode) return;
  delete [] pbfix_id;
  delete [] sE_unit_kcal;
}
 


/* ---------------------------------------------------------------------- */

int FixAddForceForce::setmask()
{
  
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixAddForceForce::init()
{
  // check variables

  

  /*if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = ((Respa *) update->integrate)->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
  test_x.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_x);
  test_y.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_y);
  test_z.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_z);
  I.clear();
  vector <interpolar_input>().swap(I);
  vector <double> data_x;
  data_x.clear();
  vector<double>().swap(data_x);
  vector <double> data_y;
  data_y.clear();
  vector<double>().swap(data_y);
  vector <double> data_z;
  data_z.clear();
  vector<double>().swap(data_z);
  string snx, sxmin, shx;
  string sny, symin,shy;
  string snz, szmin,shz;
  string sefield_x;
  double efield_x;
  string sefield_y;
  double efield_y;
  string sefield_z;
  double efield_z;
  
  ifstream file_x(elecfield_x);
   
    string line_x; 
    while (getline(file_x, line_x)){
        vector <string> v;
        v.clear();
        istringstream ss(line_x);
        string word;
        while (ss >> word) {
        v.push_back(word);
        }
        if (v[0] == "#"){continue;}
        
         if (v[0] == "object" && v[3] == "gridpositions"){
             snx = v[5];
             sny = v[6];
             snz = v[7];

        
        }
        if (v[0] == "origin"){
            sxmin = v[1];
            symin = v[2];
            szmin = v[3];
            
        }
        if (v[0] == "delta"){
            if (v[1] != "0.000000e+00"){
            shx = v[1];}
            if (v[2] != "0.000000e+00"){
            shy = v[2];}
            if (v[3] != "0.000000e+00"){
                shz = v[3];
                }
        }
       if (v[0] != "object" &&  v[0] != "origin" && v[0] != "delta"&& v[0] != "attribute"&& v[0] != "component"){
           for (int index = 0; index < v.size(); ++index) {
               
               sefield_x = v[index];
               stringstream gsefield(sefield_x);
               efield_x = 0.0;
               gsefield >> efield_x;
               data_x.push_back(efield_x);}} 
    }
    file_x.close();
    ifstream file_y(elecfield_y);
    string line_y; 
    while (getline(file_y, line_y)){
        vector <string> v_y;
        v_y.clear();
        istringstream ss(line_y);
        string word_y;
        while (ss >> word_y) {
        v_y.push_back(word_y);
        }
        if (v_y[0] == "#"){continue;}
        if (v_y[0] != "object" &&  v_y[0] != "origin" && v_y[0] != "delta"&& v_y[0] != "attribute"&& v_y[0] != "component"){
        for (int index = 0; index < v_y.size(); ++index) {
             
               sefield_y = v_y[index];
               stringstream gsefield(sefield_y);
               efield_y = 0.0;
               gsefield >> efield_y;
               data_y.push_back(efield_y);}} 
    }
    file_y.close();
  
   
    ifstream file_z(elecfield_z);
    string line_z; 
    while (getline(file_z, line_z)){

        vector <string> v_z;
        v_z.clear();
        istringstream ss(line_z);
        string word_z;
        while (ss >> word_z) {
        v_z.push_back(word_z);
        }
        if (v_z[0] == "#"){continue;}
         if (v_z[0] != "object" &&  v_z[0] != "origin" && v_z[0] != "delta"&&  v_z[0] != "attribute" && v_z[0] != "component"){
           for (int index = 0; index < v_z.size(); ++index) {
              
               sefield_z = v_z[index];
               stringstream gsefield(sefield_z);
               efield_z = 0.0;
               gsefield >> efield_z;
               data_z.push_back(efield_z);}} 
    }

    file_z.close();


    stringstream gsnx(snx);
    stringstream gsny(sny);
    stringstream gsnz(snz);
    stringstream gsxmin(sxmin);
    stringstream gsymin(symin);
    stringstream gszmin(szmin);
    stringstream gshx(shx);
    stringstream gshy(shy);
    stringstream gshz(shz);
    int nx = 0;
    int ny=0;
    int nz=0;
    double xmin=0.0;
    double ymin=0.0;
    double zmin=0.0;
    double hx = 0.0;
    double hy = 0.0;
    double hz = 0.0;
    gsnx >> nx;
    gsny >> ny;
    gsnz >> nz;
    gsxmin >> xmin;
    gsymin >> ymin;
    gszmin >> zmin;
    gshx >> hx;
    gshy >> hy;
    gshz >> hz;
    double xmax=xmin+(double(nx-1))*hx;
    double ymax=ymin+(double(ny-1))*hy;
    double zmax=zmin+(double(nz-1))*hz;
    I.push_back({nx, ny, nz, xmin, xmax,ymin, ymax, zmin, zmax, hx, hy, hz});
    cout <<"xmin "<<I[0].in_xmin<<"xmax "<<I[0].in_xmax<<"ymin "<<I[0].in_ymin<<"ymax "<<I[0].in_ymax<<"zmin "<<I[0].in_zmin<<"zmax "<<I[0].in_zmax<<endl;
    cout<<"hx "<<I[0].in_hx<<"hy "<<I[0].in_hy<<"hz "<<I[0].in_hz<<"nx "<<I[0].in_nx<<"ny "<<I[0].in_ny<<"nz "<<I[0].in_nz<<endl;
    int countLines= 0;
    cout <<"here"<<endl;
    
   
    for (int i = 0; i < nx; ++i) {
        test_x.push_back(vector<vector<double>>());
        test_y.push_back(vector<vector<double>>());
        test_z.push_back(vector<vector<double>>());
       
        for (int j = 0; j < ny; ++j) {
            test_x[i].push_back(vector<double>());
            test_y[i].push_back(vector<double>());
            test_z[i].push_back(vector<double>());
           
            for (int k = 0; k <nz; ++k) {
                countLines++;
                test_x[i][j].push_back(data_x[countLines-1]);
                test_y[i][j].push_back(data_y[countLines-1]);
                test_z[i][j].push_back(data_z[countLines-1]);
               
            }
        }
    }*/

   
    cout<<" after mesh "<<endl;
   /* stringstream gsx_Com(sx_Com);
    stringstream gsy_Com(sy_Com);
    stringstream gsz_Com(sz_Com);*/
  
    
    //stringstream gsE_unit_kcal(sE_unit_kcal);
 
   
   /* int x_Com_val = 0;
    int y_Com_val=0;
    int z_Com_val=0;*/

   
    //double E_unit_kcal_val= 0.0;
  
    
 
   /* gsx_Com >> x_Com_val;
    gsy_Com >> y_Com_val;
    gsz_Com >> z_Com_val;*/

    
    //gsE_unit_kcal >> E_unit_kcal_val;
  
   
 /*   x_Com = x_Com_val;
    y_Com = y_Com_val;
    z_Com = z_Com_val;*/
   
    //E_unit_kcal = E_unit_kcal_val;
  
    
    //cout<<" Eunit_kcal "<<E_unit_kcal<<endl;

  
  int ifix = modify->find_fix(pbfix_id);
  if (ifix < 0)
  error->all(FLERR, "fix addforce_PB: could not find referenced fix_iapbs ID");

  pbfix_index = ifix;
  pbfix = dynamic_cast<FixIapbs *>(modify->fix[ifix]);
  if (!pbfix)
    error->all(FLERR, "fix addforce_PB: referenced fix is not FixIapbs");

  std::stringstream gsE_unit_kcal(sE_unit_kcal);
  gsE_unit_kcal >> E_unit_kcal;

  cached_grid_version = -1;
  pb_Ex = pb_Ey = pb_Ez = nullptr;
  pb_nx = pb_ny = pb_nz = 0; 
}

/* ---------------------------------------------------------------------- */

void FixAddForceForce::setup(int vflag)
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

void FixAddForceForce::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */
void FixAddForceForce::refresh_pb_grid_if_needed()
{
  if (!pbfix)
    error->all(FLERR, "fix addforce_PB: pbfix is null");

  if (!pbfix->grid_ready()) {
    pb_Ex = pb_Ey = pb_Ez = nullptr;
    pb_nx = pb_ny = pb_nz = 0;
    return;
  }

  int ver = pbfix->get_grid_version();
  if (ver == cached_grid_version) return;

  pbfix->get_grid_meta(pb_nx, pb_ny, pb_nz, pb_origin, pb_h);
  pb_Ex = pbfix->Ex_ptr();
  pb_Ey = pbfix->Ey_ptr();
  pb_Ez = pbfix->Ez_ptr();

  if (!pb_Ex || !pb_Ey || !pb_Ez)
    error->all(FLERR, "fix addforce_PB: PB grid pointers are null");

  cached_grid_version = ver;

  if (comm->me == 0) {
    fprintf(stderr,
      "[addforce_PB] refreshed PB grid: version=%d step=%lld nx=%d ny=%d nz=%d origin=(%g,%g,%g) h=(%g,%g,%g)\n",
      cached_grid_version,
      (long long)pbfix->get_grid_timestep(),
      pb_nx, pb_ny, pb_nz,
      pb_origin[0], pb_origin[1], pb_origin[2],
      pb_h[0], pb_h[1], pb_h[2]);
    fflush(stderr);
  }
}
void FixAddForceForce::post_force(int vflag)
{
  


  double **f = atom->f;
  int *mask = atom->mask;
  imageint *image = atom->image;
  tagint *id = atom->tag;
  double *q = atom->q;
  int *type = atom->type;
  int nlocal = atom->nlocal;

 double *rmass = atom->rmass;
 double *mass = atom->mass;

  
  
  
  double x_Cm, y_Cm, z_Cm;
  double x_delta, y_delta, z_delta;
  double x_pos,y_pos,z_pos;
  double x_pos_move, y_pos_move, z_pos_move;

  int id_atom;


  v_init(vflag);
  maxatom = atom->nmax;

  

  
  fsum[0] = fsum[1] = fsum[2] = fsum[3] = 0.0;
  force_flag = 0;
    
  
  double **x = atom->x;
  double v[6],unwrap[3];


  refresh_pb_grid_if_needed();

  if (!pb_Ex || !pb_Ey || !pb_Ez) {
    return;
  }
  double com1[3], com2[3];
pbfix->get_dna_coms(com1, com2);

if (!std::isfinite(com1[0]) || !std::isfinite(com1[1]) || !std::isfinite(com1[2]))
  error->all(FLERR, "fix addforce_PB: invalid dna1 COM from fix_iapbs");
if (!std::isfinite(com2[0]) || !std::isfinite(com2[1]) || !std::isfinite(com2[2]))
  error->all(FLERR, "fix addforce_PB: invalid dna2 COM from fix_iapbs");

std::vector<double> com_dna1(3), com_dna2(3);
com_dna1[0] = com1[0]; com_dna1[1] = com1[1]; com_dna1[2] = com1[2];
com_dna2[0] = com2[0]; com_dna2[1] = com2[1]; com_dna2[2] = com2[2];
  if (pb_h[0] <= 0.0 || pb_h[1] <= 0.0 || pb_h[2] <= 0.0) {
    error->all(FLERR, "fix addforce_PB: invalid PB grid spacing");
}

  auto gidx = [&](int i, int j, int k) -> int {
  return (k * pb_ny + j) * pb_nx + i;
};
const double Lx = domain->prd[0];
const double Ly = domain->prd[1];
const double Lz = domain->prd[2];

const double grid_cx = pb_origin[0] + 0.5 * (pb_nx - 1) * pb_h[0];
const double grid_cy = pb_origin[1] + 0.5 * (pb_ny - 1) * pb_h[1];
const double grid_cz = pb_origin[2] + 0.5 * (pb_nz - 1) * pb_h[2];

auto wrap_near = [](double u, double ref, double L) {
  return u - std::nearbyint((u - ref) / L) * L;
};
 /* auto compute_com_of_group = [&](int gbit, double com[3]) {
  double sx=0.0, sy=0.0, sz=0.0, sm=0.0;

  for (int i = 0; i < atom->nlocal; i++) {
    if (!(atom->mask[i] & gbit)) continue;

    double unwrap[3];
    domain->unmap(atom->x[i], atom->image[i], unwrap);

    double m = (atom->rmass) ? atom->rmass[i] : atom->mass[atom->type[i]];
    sm += m;
    sx += m*unwrap[0];
    sy += m*unwrap[1];
    sz += m*unwrap[2];
  }

  double gsum[4] = {sx, sy, sz, sm};
  MPI_Allreduce(MPI_IN_PLACE, gsum, 4, MPI_DOUBLE, MPI_SUM, world);

  if (gsum[3] <= 0.0)
    error->all(FLERR, "fix addforce/PB: COM mass=0 for DNA group");

  com[0] = gsum[0]/gsum[3];
  com[1] = gsum[1]/gsum[3];
  com[2] = gsum[2]/gsum[3];
};

 double com1[3], com2[3], mid[3];
compute_com_of_group(groupbit_dna1, com1);
compute_com_of_group(groupbit_dna2, com2);

mid[0] = 0.5*(com1[0] + com2[0]);
mid[1] = 0.5*(com1[1] + com2[1]);
mid[2] = 0.5*(com1[2] + com2[2]);

auto minimg = [&](double d, double prd) {
  return d - prd * nearbyint(d/prd);
};
*/
if (comm->me == 0) {
  static bigint last_print_step = -1;
  if (update->ntimestep != last_print_step) {
    fprintf(stderr,
            "[addforce_PB] step=%lld E_unit_kcal = %.9f\n",
            (long long) update->ntimestep, E_unit_kcal);
    fflush(stderr);
    last_print_step = update->ntimestep;
  }
}

    for (int index = 0; index < nlocal; index++) {
        if (mask[index] & groupbit) {
       
        
        
        /*x_pos = (x[index][0]); //pos v angrstremih
        y_pos = (x[index][1]);
        z_pos = (x[index][2]);*/
        

        x_pos = wrap_near(x[index][0], grid_cx, Lx);
        y_pos = wrap_near(x[index][1], grid_cy, Ly);
        z_pos = wrap_near(x[index][2], grid_cz, Lz);


        double rdna1_x;
        double rdna1_y;
        double rdna1_z;
        double rdna1_x_norm;
        double rdna1_y_norm;
        double rdna1_z_norm;
        
        double rdna2_x;
        double rdna2_y;
        double rdna2_z;
        double rdna2_x_norm;
        double rdna2_y_norm;
        double rdna2_z_norm;
    
    
        id_atom = id[index];
        
        double charg = q[index];
 
    
        
        
        vector <double> x_baze;
        vector <double> z_baze;
        vector <double> y_baze;
        
        
        vector <double> points_x;
        vector <double> points_y;
        vector <double> points_z;
        
      
        
        //if ((x_pos > (I[0].in_xmax))|| (x_pos < (I[0].in_xmin))) {cout << "x out of range "<<x_pos<< "  "<< I[0].in_xmax-x_Com<<endl; exit(EXIT_FAILURE);}
        //if ((y_pos > (I[0].in_ymax) )|| (y_pos < (I[0].in_ymin))) {cout << "y out of range "<< y_pos<<endl; exit(EXIT_FAILURE);}
        //if ((z_pos > (I[0].in_zmax))|| (z_pos < (I[0].in_zmin))) {cout << "z out of range "<< z_pos<<" min "<<(I[0].in_zmin-z_Com)<<" max "<<(I[0].in_zmax -z_Com)<<endl; exit(EXIT_FAILURE);}
        
        vector <double> list;
       
        size_t ihi, jhi, khi, ilo, jlo, klo;    
      
        double ifloat, jfloat, kfloat;
        double u_x = 0.0;
        double u_y = 0.0;
        double u_z = 0.0;
        
        
        
        /*ifloat = (x_pos-(I[0].in_xmin))/I[0].in_hx;
        jfloat = (y_pos-(I[0].in_ymin))/I[0].in_hy;
        kfloat = (z_pos-(I[0].in_zmin))/I[0].in_hz;*/
        
        ifloat = (x_pos - pb_origin[0]) / pb_h[0];
        jfloat = (y_pos - pb_origin[1]) / pb_h[1];
        kfloat = (z_pos - pb_origin[2]) / pb_h[2];

        rdna1_x = x_pos  - com_dna1[0] ;
        rdna1_y = y_pos - com_dna1[1] ;
        rdna1_z = z_pos - com_dna1[2]; 
        double norm1 =  std::sqrt(rdna1_x*rdna1_x+rdna1_y*rdna1_y+rdna1_z*rdna1_z);
        /*if (norm1 <= 8){
        rdna1_x_norm = rdna1_x / norm1;
        rdna1_y_norm = rdna1_y / norm1;
        rdna1_z_norm = rdna1_z/ norm1;}
        if (norm1 > 8) {
        rdna1_x_norm = 0.0;
        rdna1_y_norm = 0.0;
        rdna1_z_norm = 0.0;}*/
        

        if (norm1 > 0.0 && norm1 <= 8.0) {
        rdna1_x_norm = rdna1_x / norm1;
        rdna1_y_norm = rdna1_y / norm1;
        rdna1_z_norm = rdna1_z / norm1;
      } else {
        rdna1_x_norm = 0.0;
        rdna1_y_norm = 0.0;
        rdna1_z_norm = 0.0;
      }


        rdna2_x = x_pos  - com_dna2[0];
        rdna2_y = y_pos - com_dna2[1];
        rdna2_z = z_pos - com_dna2[2]; 
        double norm2 =  std::sqrt(rdna2_x*rdna2_x+rdna2_y*rdna2_y+rdna2_z*rdna2_z);
        /*if (norm2 <= 8){
        rdna2_x_norm = rdna2_x / norm2;
        rdna2_y_norm = rdna2_y / norm2;
        rdna2_z_norm = rdna2_z/ norm2;}
        if (norm2 > 8) {
        rdna2_x_norm = 0.0;
        rdna2_y_norm = 0.0;
        rdna2_z_norm = 0.0;}*/
        
        if (norm2 > 0.0 && norm2 <= 8.0) {
        rdna2_x_norm = rdna2_x / norm2;
        rdna2_y_norm = rdna2_y / norm2;
        rdna2_z_norm = rdna2_z / norm2;
      } else {
        rdna2_x_norm = 0.0;
        rdna2_y_norm = 0.0;
        rdna2_z_norm = 0.0;
      }





      /*  double dx1 = minimg(x_pos - com1[0], domain->xprd);
        double dy1 = minimg(y_pos - com1[1], domain->yprd);
        double dz1 = minimg(z_pos - com1[2], domain->zprd); // only if z is periodic

        double r1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
        double dx2 = minimg(x_pos - com2[0], domain->xprd);
        double dy2 = minimg(y_pos - com2[1], domain->yprd);
        double dz2 = minimg(z_pos - com2[2], domain->zprd);
        double r2  = sqrt(dx2*dx2 + dy2*dy2 + dz2*dz2);

        double dxm = minimg(x_pos - mid[0], domain->xprd);
        double dym = minimg(y_pos - mid[1], domain->yprd);
        double dzm = minimg(z_pos - mid[2], domain->zprd);
        double rm  = sqrt(dxm*dxm + dym*dym + dzm*dzm);

        
        auto unit_if_inside = [&](double dx, double dy, double dz, double rcut,
                          double &ux, double &uy, double &uz) {
        double r = sqrt(dx*dx + dy*dy + dz*dz);
        if (r > 0.0 && r <= rcut) {
            ux = dx/r; uy = dy/r; uz = dz/r;
        } else {
            ux = 0.0; uy = 0.0; uz = 0.0;
        }
        };
        double u1x,u1y,u1z, u2x,u2y,u2z, umx,umy,umz;
        unit_if_inside(dx1,dy1,dz1, 8.0, u1x,u1y,u1z);
        unit_if_inside(dx2,dy2,dz2, 8.0, u2x,u2y,u2z);
        unit_if_inside(dxm,dym,dzm, 8.0, umx,umy,umz);*/

        
        ihi = (int)ceil(ifloat);
        ilo = (int)floor(ifloat);
        jhi = (int)ceil(jfloat);
        jlo = (int)floor(jfloat);
        khi = (int)ceil(kfloat);
        klo = (int)floor(kfloat);
        
        int Vgrid_digits = 9; //tudi v APBS toliko 6
        double Vcompare = pow(10,-1*(Vgrid_digits - 2));
        /*if ((x_pos > ((I[0].in_xmin))) && (y_pos > ((I[0].in_ymin))) && (z_pos > ((I[0].in_zmin)))){
        if ((ihi<I[0].in_nx) && (jhi<I[0].in_ny) && (khi<I[0].in_nz))*/// && (ilo>=0.0) && (jlo>=0.0) && (klo>=0.0)) //&& ((ihi != ilo) && (jhi != jlo) && (khi != klo))){
        if (ilo >= 0 && ihi < pb_nx &&
        jlo >= 0 && jhi < pb_ny &&
        klo >= 0 && khi < pb_nz) {
        
        
        double dx = (ifloat - double(ilo));
        double dy = (jfloat - double(jlo));
        double dz = (kfloat - double(klo));
        int a1,a2,a3,a4,a5,a6,a7,a8;
        int b1,b2,b3,b4,b5,b6,b7,b8;
        int c1,c2,c3,c4,c5,c6,c7,c8;
        
        a1 = a2 = a3 = a4 = ihi;
        a5 = a6=a7=a8 = ilo;
        b1 = b3 = b5 = b7 = jhi;
        b2 = b4=b6=b8 = jlo;
        c1=c2=c5=c6= khi;
        c3=c4=c7=c8 = klo;
        
        /*u_x =(dx      *dy      *dz      *test_x[a1][b1][c1]
        + dx      *(1.0-dy)*dz      *test_x[a2][b2][c2]
        + dx      *dy      *(1.0-dz)*test_x[a3][b3][c3]
        + dx      *(1.0-dy)*(1.0-dz)*test_x[a4][b4][c4]
        + (1.0-dx)*dy      *dz      *test_x[a5][b5][c5]
        + (1.0-dx)*(1.0-dy)*dz      *test_x[a6][b6][c6]
        + (1.0-dx)*dy      *(1.0-dz)*test_x[a7][b7][c7]
        + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_x[a8][b8][c8]);
        
        u_y =(dx      *dy      *dz      *test_y[a1][b1][c1]
        + dx      *(1.0-dy)*dz      *test_y[a2][b2][c2]
        + dx      *dy      *(1.0-dz)*test_y[a3][b3][c3]
        + dx      *(1.0-dy)*(1.0-dz)*test_y[a4][b4][c4]
        + (1.0-dx)*dy      *dz      *test_y[a5][b5][c5]
        + (1.0-dx)*(1.0-dy)*dz      *test_y[a6][b6][c6]
        + (1.0-dx)*dy      *(1.0-dz)*test_y[a7][b7][c7]
        + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_y[a8][b8][c8]);
        
        u_z =(dx      *dy      *dz      *test_z[a1][b1][c1]
        + dx      *(1.0-dy)*dz      *test_z[a2][b2][c2]
        + dx      *dy      *(1.0-dz)*test_z[a3][b3][c3]
        + dx      *(1.0-dy)*(1.0-dz)*test_z[a4][b4][c4]
        + (1.0-dx)*dy      *dz      *test_z[a5][b5][c5]
        + (1.0-dx)*(1.0-dy)*dz      *test_z[a6][b6][c6]
        + (1.0-dx)*dy      *(1.0-dz)*test_z[a7][b7][c7]
        + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_z[a8][b8][c8]); */
            


        u_x =(dx      *dy      *dz      *pb_Ex[gidx(a1,b1,c1)]
        + dx      *(1.0-dy)*dz      *pb_Ex[gidx(a2,b2,c2)]
        + dx      *dy      *(1.0-dz)*pb_Ex[gidx(a3,b3,c3)]
        + dx      *(1.0-dy)*(1.0-dz)*pb_Ex[gidx(a4,b4,c4)]
        + (1.0-dx)*dy      *dz      *pb_Ex[gidx(a5,b5,c5)]
        + (1.0-dx)*(1.0-dy)*dz      *pb_Ex[gidx(a6,b6,c6)]
        + (1.0-dx)*dy      *(1.0-dz)*pb_Ex[gidx(a7,b7,c7)]
        + (1.0-dx)*(1.0-dy)*(1.0-dz)*pb_Ex[gidx(a8,b8,c8)]);
        
        u_y =(dx      *dy      *dz      *pb_Ey[gidx(a1,b1,c1)]
        + dx      *(1.0-dy)*dz      *pb_Ey[gidx(a2,b2,c2)]
        + dx      *dy      *(1.0-dz)*pb_Ey[gidx(a3,b3,c3)]
        + dx      *(1.0-dy)*(1.0-dz)*pb_Ey[gidx(a4,b4,c4)]
        + (1.0-dx)*dy      *dz      *pb_Ey[gidx(a5,b5,c5)]
        + (1.0-dx)*(1.0-dy)*dz      *pb_Ey[gidx(a6,b6,c6)]
        + (1.0-dx)*dy      *(1.0-dz)*pb_Ey[gidx(a7,b7,c7)]
        + (1.0-dx)*(1.0-dy)*(1.0-dz)*pb_Ey[gidx(a8,b8,c8)]);
        
        u_z =(dx      *dy      *dz      *pb_Ez[gidx(a1,b1,c1)]
        + dx      *(1.0-dy)*dz      *pb_Ez[gidx(a2,b2,c2)]
        + dx      *dy      *(1.0-dz)*pb_Ez[gidx(a3,b3,c3)]
        + dx      *(1.0-dy)*(1.0-dz)*pb_Ez[gidx(a4,b4,c4)]
        + (1.0-dx)*dy      *dz      *pb_Ez[gidx(a5,b5,c5)]
        + (1.0-dx)*(1.0-dy)*dz      *pb_Ez[gidx(a6,b6,c6)]
        + (1.0-dx)*dy      *(1.0-dz)*pb_Ez[gidx(a7,b7,c7)]
        + (1.0-dx)*(1.0-dy)*(1.0-dz)*pb_Ez[gidx(a8,b8,c8)]);


        }
        
        
        /*else{exit(EXIT_FAILURE);
           }*/

        else {
        continue;
        }
       
        /*double x_efield = -u_x *E_unit_kcal; // //F[eV/A] =- E[V/A]*q - ker iz APBS je samo gradient pot
        double y_efield = -u_y *E_unit_kcal; //
        double z_efield = -u_z *E_unit_kcal;*/
        double x_efield = -u_x *E_unit_kcal*charg+ 0.001*rdna1_x_norm+0.001*rdna2_x_norm; //0.001*rdna_x_norm; //0.001*rdna1_x_norm+0.001*rdna2_x_norm; // //F[eV/A] =- E[V/A]*q - ker iz APBS je samo gradient pot
        double y_efield = -u_y *E_unit_kcal*charg+0.001*rdna1_y_norm+0.001*rdna2_y_norm; //0.001*rdna_y_norm; //0.001*rdna1_y_norm+0.001*rdna2_y_norm; //
        double z_efield = -u_z *E_unit_kcal*charg+0.001*rdna1_z_norm+0.001*rdna2_z_norm; //0.001*rdna_z_norm; //0.001*rdna1_z_norm+0.001*rdna2_z_norm;
   
        

        f[index][0] += x_efield ;//* charg;
        f[index][1] += y_efield ;//* charg;
        f[index][2] += z_efield ;//* charg;
      
      
        domain->unmap(x[index], image[index], unwrap);

        fsum[0] -= x_efield*unwrap[0] + y_efield*unwrap[1] + z_efield*unwrap[2];
        fsum[1] += x_efield;
        fsum[2] += y_efield;
        fsum[3] += z_efield;

        if (evflag) {
          v[0] = x_efield * unwrap[0];
          v[1] = y_efield * unwrap[1];
          v[2] = z_efield * unwrap[2];
          v[3] = x_efield * unwrap[1];
          v[4] = x_efield * unwrap[2];
          v[5] = y_efield * unwrap[2];
          v_tally(index, v);
        }
      }
    }
}


/* ---------------------------------------------------------------------- */

void FixAddForceForce::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixAddForceForce::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   potential energy of added force
------------------------------------------------------------------------- */

double FixAddForceForce::compute_scalar()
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

double FixAddForceForce::compute_vector(int n)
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

double FixAddForceForce::memory_usage()
{
  double bytes = 0.0;
  //if (varflag == ATOM) bytes = maxatom*4 * sizeof(double);
  bytes = atom->nmax * 4 * sizeof(double);
  return bytes;
}
