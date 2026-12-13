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

#include "fix_addforce_force_perion.h"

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

FixAddForceForcePerion::FixAddForceForcePerion(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg < 7) error->all(FLERR,"Illegal fix addforce command");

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

  
  elecfield_x_Na = arg[4];
  elecfield_y_Na = arg[5];
  elecfield_z_Na = arg[6];
  elecfield_x_Cl = arg[7];
  elecfield_y_Cl = arg[8];
  elecfield_z_Cl = arg[9];
 
  sE_unit_kcal = arg[10];
  stype_Cl = arg[11];
  stype_Na = arg[12];
  
 

  force_flag = 0;
  //foriginal[0] = foriginal[1] = foriginal[2] = foriginal[3] = 0.0;
  fsum[0] = fsum[1] = fsum[2] = fsum[3] = 0.0;
  maxatom = atom->nmax; // v org  maxatom = 1;
  maxatom_energy = 0;

}

/* ---------------------------------------------------------------------- */

FixAddForceForcePerion::~FixAddForceForcePerion()
{ if (copymode) return;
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

int FixAddForceForcePerion::setmask()
{
  //datamask_read = datamask_modify = 0;

  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixAddForceForcePerion::init()
{
  // check variables

  

  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = ((Respa *) update->integrate)->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
  test_x_Na.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_x_Na);
  test_y_Na.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_y_Na);
  test_z_Na.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_z_Na);
  test_x_Cl.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_x_Cl);
  test_y_Cl.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_y_Cl);
  test_z_Cl.clear();
  std::vector < std::vector < std::vector<double> > >().swap(test_z_Cl);
  I.clear();
  vector <interpolar_input>().swap(I);
  vector <double> data_x_Na;
  data_x_Na.clear();
  vector<double>().swap(data_x_Na);
  vector <double> data_y_Na;
  data_y_Na.clear();
  vector<double>().swap(data_y_Na);
  vector <double> data_z_Na;
  data_z_Na.clear();
  vector<double>().swap(data_z_Na);
  vector <double> data_x_Cl;
  data_x_Cl.clear();
  vector<double>().swap(data_x_Cl);
  vector <double> data_y_Cl;
  data_y_Cl.clear();
  vector<double>().swap(data_y_Cl);
  vector <double> data_z_Cl;
  data_z_Cl.clear();
  vector<double>().swap(data_z_Cl);
  string snx, sxmin, shx;
  string sny, symin,shy;
  string snz, szmin,shz;
  //string sefield_x;
  //double efield_x;
  //string sefield_y;
  //double efield_y;
  //string sefield_z;
  //double efield_z;
  
  ifstream file_x_Na(elecfield_x_Na);
    //cout <<edens_x<<"   tz"<<endl;
    string line_x; //naredi prostor, kjer se shranijo podatki in sicer string object
    while (getline(file_x_Na, line_x)){
        vector <string> v;
        v.clear();
        istringstream ss(line_x);
        string word;
        string sefield_x;
        double efield_x;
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
            /*sxmin = 0.0;
            symin = 0.0;
            szmin = 0.0;*/
            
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
               //cout << v[index] << endl;
               sefield_x = v[index];
               stringstream gsefield(sefield_x);
               efield_x = 0.0;
               gsefield >> efield_x;
               data_x_Na.push_back(efield_x);}} //DODALA E_UNIT
    }
    file_x_Na.close();
    ifstream file_y_Na(elecfield_y_Na);
    string line_y; //naredi prostor, kjer se shranijo podatki in sicer string object
    while (getline(file_y_Na, line_y)){
        vector <string> v_y;
        v_y.clear();
        istringstream ss(line_y);
        string word_y;
        string sefield_y;
        double efield_y;
        while (ss >> word_y) {
        v_y.push_back(word_y);
        }
        if (v_y[0] == "#"){continue;}
        if (v_y[0] != "object" &&  v_y[0] != "origin" && v_y[0] != "delta"&& v_y[0] != "attribute"&& v_y[0] != "component"){
        for (int index = 0; index < v_y.size(); ++index) {
               //cout << v[index] << endl;
               sefield_y = v_y[index];
               stringstream gsefield(sefield_y);
               efield_y = 0.0;
               gsefield >> efield_y;
               data_y_Na.push_back(efield_y);}} //DODALA E_UNIT
    }
    file_y_Na.close();
    // cout <<"file_closed"<<"size of data_y "<<data_y.size()<<endl;
   
    ifstream file_z_Na(elecfield_z_Na);
    string line_z; //naredi prostor, kjer se shranijo podatki in sicer string object
    while (getline(file_z_Na, line_z)){

        vector <string> v_z;
        v_z.clear();
        istringstream ss(line_z);
        string word_z;
        string sefield_z;
        double efield_z;
        while (ss >> word_z) {
        v_z.push_back(word_z);
        }
        if (v_z[0] == "#"){continue;}
         if (v_z[0] != "object" &&  v_z[0] != "origin" && v_z[0] != "delta"&&  v_z[0] != "attribute" && v_z[0] != "component"){
           for (int index = 0; index < v_z.size(); ++index) {
               //cout << v[index] << endl;
               sefield_z = v_z[index];
               stringstream gsefield(sefield_z);
               efield_z = 0.0;
               gsefield >> efield_z;
               data_z_Na.push_back(efield_z);}} //DODALA E_UNIT
    }

    file_z_Na.close();
    
    ifstream file_x_Cl(elecfield_x_Cl);
    string line_x_Cl; //naredi prostor, kjer se shranijo podatki in sicer string object
    while (getline(file_x_Cl, line_x_Cl)){
        vector <string> v_x;
        v_x.clear();
        istringstream ss(line_x_Cl);
        string word_x;
        string sefield_x;
        double efield_x;
        while (ss >> word_x) {
        v_x.push_back(word_x);
        }
        if (v_x[0] == "#"){continue;}
        if (v_x[0] != "object" &&  v_x[0] != "origin" && v_x[0] != "delta"&& v_x[0] != "attribute"&& v_x[0] != "component"){
        for (int index = 0; index < v_x.size(); ++index) {
               //cout << v[index] << endl;
               sefield_x = v_x[index];
               stringstream gsefield(sefield_x);
               efield_x = 0.0;
               gsefield >> efield_x;
               data_x_Cl.push_back(efield_x);}} //DODALA E_UNIT
    }
    file_x_Cl.close();
    
    ifstream file_y_Cl(elecfield_y_Cl);
    string line_y_Cl; //naredi prostor, kjer se shranijo podatki in sicer string object
    while (getline(file_y_Cl, line_y_Cl)){
        vector <string> v_y;
        v_y.clear();
        istringstream ss(line_y_Cl);
        string word_y;
        string sefield_y;
        double efield_y;
        while (ss >> word_y) {
        v_y.push_back(word_y);
        }
        if (v_y[0] == "#"){continue;}
        if (v_y[0] != "object" &&  v_y[0] != "origin" && v_y[0] != "delta"&& v_y[0] != "attribute"&& v_y[0] != "component"){
        for (int index = 0; index < v_y.size(); ++index) {
               //cout << v[index] << endl;
               sefield_y = v_y[index];
               stringstream gsefield(sefield_y);
               efield_y = 0.0;
               gsefield >> efield_y;
               data_y_Cl.push_back(efield_y);}} //DODALA E_UNIT
    }
    file_y_Cl.close();
    // cout <<"file_closed"<<"size of data_y "<<data_y.size()<<endl;
   
    ifstream file_z_Cl(elecfield_z_Cl);
    string line_z_Cl; //naredi prostor, kjer se shranijo podatki in sicer string object
    while (getline(file_z_Cl, line_z_Cl)){

        vector <string> v_z;
        v_z.clear();
        istringstream ss(line_z_Cl);
        string word_z;
        string sefield_z;
        double efield_z;
        while (ss >> word_z) {
        v_z.push_back(word_z);
        }
        if (v_z[0] == "#"){continue;}
         if (v_z[0] != "object" &&  v_z[0] != "origin" && v_z[0] != "delta"&&  v_z[0] != "attribute" && v_z[0] != "component"){
           for (int index = 0; index < v_z.size(); ++index) {
               //cout << v[index] << endl;
               sefield_z = v_z[index];
               stringstream gsefield(sefield_z);
               efield_z = 0.0;
               gsefield >> efield_z;
               data_z_Cl.push_back(efield_z);}} //DODALA E_UNIT
    }

    file_z_Cl.close();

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
        test_x_Na.push_back(vector<vector<double>>());
        test_y_Na.push_back(vector<vector<double>>());
        test_z_Na.push_back(vector<vector<double>>());
        test_x_Cl.push_back(vector<vector<double>>());
        test_y_Cl.push_back(vector<vector<double>>());
        test_z_Cl.push_back(vector<vector<double>>());
       
        for (int j = 0; j < ny; ++j) {
            test_x_Na[i].push_back(vector<double>());
            test_y_Na[i].push_back(vector<double>());
            test_z_Na[i].push_back(vector<double>());
            test_x_Cl[i].push_back(vector<double>());
            test_y_Cl[i].push_back(vector<double>());
            test_z_Cl[i].push_back(vector<double>());
           
            for (int k = 0; k <nz; ++k) {
                countLines++;
                test_x_Na[i][j].push_back(data_x_Na[countLines-1]);
                test_y_Na[i][j].push_back(data_y_Na[countLines-1]);
                test_z_Na[i][j].push_back(data_z_Na[countLines-1]);
                test_x_Cl[i][j].push_back(data_x_Cl[countLines-1]);
                test_y_Cl[i][j].push_back(data_y_Cl[countLines-1]);
                test_z_Cl[i][j].push_back(data_z_Cl[countLines-1]);
               
            }
        }
    }

   
    
    
    stringstream gsE_unit_kcal(sE_unit_kcal);
    stringstream gstype_Cl(stype_Cl);
    stringstream gstype_Na(stype_Na);
 
    double E_unit_kcal_val= 0.0;
    int type_Cl_val=0;
    int type_Na_val=0;

    gsE_unit_kcal >> E_unit_kcal_val;
    gstype_Cl >> type_Cl_val;
    gstype_Na >> type_Na_val;
    
   
    E_unit_kcal = E_unit_kcal_val;
   
    type_Cl = type_Cl_val;
    type_Na = type_Na_val;
    
    cout<<" Eunit_kcal "<<E_unit_kcal<<" type Cl "<<type_Cl_val<<" type Na "<<type_Na_val<<endl;
}

/* ---------------------------------------------------------------------- */

void FixAddForceForcePerion::setup(int vflag)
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

void FixAddForceForcePerion::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixAddForceForcePerion::post_force(int vflag)
{
  
  double **f = atom->f;
  int *mask = atom->mask;
  imageint *image = atom->image;
  tagint *id = atom->tag;
  double *q = atom->q;
  int *type = atom->type;
  int nlocal = atom->nlocal;

  
  double x_pos,y_pos,z_pos;
 
  int id_atom;
  //if (update->ntimestep % nevery) return;

  // virial setup

  v_init(vflag);
  maxatom = atom->nmax;

  // foriginal[0] = "potential energy" for added force
  // foriginal[123] = force on atoms before extra force added
  
  // fsum[0] = "potential energy" for added force
  // fsum[123] = extra force added to atoms

  //foriginal[0] = foriginal[1] = foriginal[2] = foriginal[3] = 0.0;
  fsum[0] = fsum[1] = fsum[2] = fsum[3] = 0.0;
  force_flag = 0;
    
  
  double **x = atom->x;
  double v[6],unwrap[3];

   // modify->clearstep_compute();

 

    for (int index = 0; index < nlocal; index++) {
        if (mask[index] & groupbit) {
       
        
        
        x_pos = (x[index][0]); //pos v angrstremih
        y_pos = (x[index][1]);
        z_pos = (x[index][2]);
      
        id_atom = id[index];
        
        double charg = q[index];
 
        int type_atom = type[index];
        
        vector <double> x_baze;
        vector <double> z_baze;
        vector <double> y_baze;
        
        
        vector <double> points_x;
        vector <double> points_y;
        vector <double> points_z;
        
        double rdna_x;
        double rdna_y;
        double rdna_z;
        double rdna_x_norm;
        double rdna_y_norm;
        double rdna_z_norm;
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
        
        
        if ((x_pos > (I[0].in_xmax))|| (x_pos < (I[0].in_xmin))) {cout << "x out of range "<<x_pos<< "  "<< endl; exit(EXIT_FAILURE);}
        if ((y_pos > (I[0].in_ymax) )|| (y_pos < (I[0].in_ymin))) {cout << "y out of range "<< y_pos<<endl; exit(EXIT_FAILURE);}
        if ((z_pos > (I[0].in_zmax))|| (z_pos < (I[0].in_zmin))) {cout << "z out of range "<< z_pos<<endl; exit(EXIT_FAILURE);}
        
        vector <double> list;
       
        size_t ihi, jhi, khi, ilo, jlo, klo;    
       // cout <<" OK3"<<endl;
        double ifloat, jfloat, kfloat;
        double u_x = 0.0;
        double u_y = 0.0;
        double u_z = 0.0;
        
        /*ifloat = (x_pos-(I[0].in_xmin+x_delta))/I[0].in_hx;
        jfloat = (y_pos-(I[0].in_ymin+y_delta))/I[0].in_hy;
        kfloat = (z_pos-(I[0].in_zmin+z_delta))/I[0].in_hz;*/
        
        ifloat = (x_pos-(I[0].in_xmin))/I[0].in_hx;
        jfloat = (y_pos-(I[0].in_ymin))/I[0].in_hy;
        kfloat = (z_pos-(I[0].in_zmin))/I[0].in_hz;
        
        //cout <<std::fixed << std::setprecision(8);// << ifloat; //tudi APBS 6
        //cout <<std::fixed << std::setprecision(8);// << jfloat;
        //cout <<std::fixed << std::setprecision(8);// << kfloat;
        
        rdna_x = x_pos  - 49.86 ;
        rdna_y = y_pos - 50.04 ;
        rdna_z = z_pos - 17.00; 
        double norm =  std::sqrt(rdna_x*rdna_x+rdna_y*rdna_y+rdna_z*rdna_z);
        
        if (norm <= 8){
            rdna_x_norm = rdna_x / norm;
            rdna_y_norm = rdna_y /norm;
            rdna_z_norm = rdna_z/norm;}
        if (norm > 8) {
            rdna_x_norm = 0.0;
            rdna_y_norm = 0.0;
            rdna_z_norm = 0.0;}
        
        rdna1_x = x_pos  - 26.01 ;
        rdna1_y = y_pos - 25.99 ;
        rdna1_z = z_pos - 17.34; 
        double norm1 =  std::sqrt(rdna1_x*rdna1_x+rdna1_y*rdna1_y+rdna1_z*rdna1_z);
        if (norm1 <= 8){
        rdna1_x_norm = rdna1_x / norm1;
        rdna1_y_norm = rdna1_y / norm1;
        rdna1_z_norm = rdna1_z/ norm1;}
        if (norm1 > 8) {
        rdna1_x_norm = 0.0;
        rdna1_y_norm = 0.0;
        rdna1_z_norm = 0.0;}
        
        rdna2_x = x_pos  - 54.01 ;
        rdna2_y = y_pos - 53.99 ;
        rdna2_z = z_pos - 17.34; 
        double norm2 =  std::sqrt(rdna2_x*rdna2_x+rdna2_y*rdna2_y+rdna2_z*rdna2_z);
        if (norm2 <= 8){
        rdna2_x_norm = rdna2_x / norm2;
        rdna2_y_norm = rdna2_y / norm2;
        rdna2_z_norm = rdna2_z/ norm2;}
        if (norm2 > 8) {
        rdna2_x_norm = 0.0;
        rdna2_y_norm = 0.0;
        rdna2_z_norm = 0.0;}
        
        ihi = (int)ceil(ifloat);
        ilo = (int)floor(ifloat);
        jhi = (int)ceil(jfloat);
        jlo = (int)floor(jfloat);
        khi = (int)ceil(kfloat);
        klo = (int)floor(kfloat);
        
        int Vgrid_digits = 9; //tudi v APBS toliko 6
        double Vcompare = pow(10,-1*(Vgrid_digits - 2));
        if ((x_pos > ((I[0].in_xmin))) && (y_pos > ((I[0].in_ymin))) && (z_pos > ((I[0].in_zmin)))){
        if ((ihi<I[0].in_nx) && (jhi<I[0].in_ny) && (khi<I[0].in_nz))// && (ilo>=0.0) && (jlo>=0.0) && (klo>=0.0)) //&& ((ihi != ilo) && (jhi != jlo) && (khi != klo))){
        {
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
        
        if (type_atom == type_Cl){
        u_x =(dx      *dy      *dz      *test_x_Cl[a1][b1][c1]
            + dx      *(1.0-dy)*dz      *test_x_Cl[a2][b2][c2]
            + dx      *dy      *(1.0-dz)*test_x_Cl[a3][b3][c3]
            + dx      *(1.0-dy)*(1.0-dz)*test_x_Cl[a4][b4][c4]
            + (1.0-dx)*dy      *dz      *test_x_Cl[a5][b5][c5]
            + (1.0-dx)*(1.0-dy)*dz      *test_x_Cl[a6][b6][c6]
            + (1.0-dx)*dy      *(1.0-dz)*test_x_Cl[a7][b7][c7]
            + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_x_Cl[a8][b8][c8]);

        u_y =(dx      *dy      *dz      *test_y_Cl[a1][b1][c1]
            + dx      *(1.0-dy)*dz      *test_y_Cl[a2][b2][c2]
            + dx      *dy      *(1.0-dz)*test_y_Cl[a3][b3][c3]
            + dx      *(1.0-dy)*(1.0-dz)*test_y_Cl[a4][b4][c4]
            + (1.0-dx)*dy      *dz      *test_y_Cl[a5][b5][c5]
            + (1.0-dx)*(1.0-dy)*dz      *test_y_Cl[a6][b6][c6]
            + (1.0-dx)*dy      *(1.0-dz)*test_y_Cl[a7][b7][c7]
            + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_y_Cl[a8][b8][c8]);
                
        u_z =(dx      *dy      *dz      *test_z_Cl[a1][b1][c1]
            + dx      *(1.0-dy)*dz      *test_z_Cl[a2][b2][c2]
            + dx      *dy      *(1.0-dz)*test_z_Cl[a3][b3][c3]
            + dx      *(1.0-dy)*(1.0-dz)*test_z_Cl[a4][b4][c4]
            + (1.0-dx)*dy      *dz      *test_z_Cl[a5][b5][c5]
            + (1.0-dx)*(1.0-dy)*dz      *test_z_Cl[a6][b6][c6]
            + (1.0-dx)*dy      *(1.0-dz)*test_z_Cl[a7][b7][c7]
            + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_z_Cl[a8][b8][c8]);}
                    
        if (type_atom == type_Na){
        u_x =(dx      *dy      *dz      *test_x_Na[a1][b1][c1]
            + dx      *(1.0-dy)*dz      *test_x_Na[a2][b2][c2]
            + dx      *dy      *(1.0-dz)*test_x_Na[a3][b3][c3]
            + dx      *(1.0-dy)*(1.0-dz)*test_x_Na[a4][b4][c4]
            + (1.0-dx)*dy      *dz      *test_x_Na[a5][b5][c5]
            + (1.0-dx)*(1.0-dy)*dz      *test_x_Na[a6][b6][c6]
            + (1.0-dx)*dy      *(1.0-dz)*test_x_Na[a7][b7][c7]
            + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_x_Na[a8][b8][c8]);

        u_y =(dx      *dy      *dz      *test_y_Na[a1][b1][c1]
            + dx      *(1.0-dy)*dz      *test_y_Na[a2][b2][c2]
            + dx      *dy      *(1.0-dz)*test_y_Na[a3][b3][c3]
            + dx      *(1.0-dy)*(1.0-dz)*test_y_Na[a4][b4][c4]
            + (1.0-dx)*dy      *dz      *test_y_Na[a5][b5][c5]
            + (1.0-dx)*(1.0-dy)*dz      *test_y_Na[a6][b6][c6]
            + (1.0-dx)*dy      *(1.0-dz)*test_y_Na[a7][b7][c7]
            + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_y_Na[a8][b8][c8]);
                
        u_z =(dx      *dy      *dz      *test_z_Na[a1][b1][c1]
            + dx      *(1.0-dy)*dz      *test_z_Na[a2][b2][c2]
            + dx      *dy      *(1.0-dz)*test_z_Na[a3][b3][c3]
            + dx      *(1.0-dy)*(1.0-dz)*test_z_Na[a4][b4][c4]
            + (1.0-dx)*dy      *dz      *test_z_Na[a5][b5][c5]
            + (1.0-dx)*(1.0-dy)*dz      *test_z_Na[a6][b6][c6]
            + (1.0-dx)*dy      *(1.0-dz)*test_z_Na[a7][b7][c7]
            + (1.0-dx)*(1.0-dy)*(1.0-dz)*test_z_Na[a8][b8][c8]);}
            
        }}
        
        
        else{exit(EXIT_FAILURE);
            /*u_x = 0.0;
            u_y = 0.0;
            u_z = 0.0;*/}
       
        double x_efield = -u_x *E_unit_kcal*charg+ 0.001*rdna1_x_norm+0.001*rdna2_x_norm; //0.001*rdna_x_norm; //0.001*rdna1_x_norm+0.001*rdna2_x_norm; // //F[eV/A] =- E[V/A]*q - ker iz APBS je samo gradient pot
        double y_efield = -u_y *E_unit_kcal*charg+0.001*rdna1_y_norm+0.001*rdna2_y_norm; //charg+0.001*rdna_y_norm; //0.001*rdna1_y_norm+0.001*rdna2_y_norm; //
        double z_efield = -u_z *E_unit_kcal*charg+0.001*rdna1_z_norm+0.001*rdna2_z_norm; //charg+0.001*rdna_z_norm; //0.001*rdna1_z_norm+0.001*rdna2_z_norm;
        
        /*elforce_x[index]=x_efield;
        
        elforce_y[index]=y_efield;
        
        elforce_z[index] =z_efield;*/
        
        
        /*foriginal[1] += f[index][0];
       foriginal[2] += f[index][1];
       foriginal[3] += f[index][2];*/
        
        

        f[index][0] += x_efield;
        f[index][1] += y_efield;
        f[index][2] += z_efield;
       /* if (ri_bead < 10 ){
        std::cout << "before x "<<x_efield * charg <<  " befor fy "<<y_efield * charg<<" beforez "<<z_efield * charg << " type "<<type[index] <<" tag "<<id[index]<< " i "<< index <<" ri_bead "<<ri_bead<<std::endl;}*/
      
        domain->unmap(x[index],image[index],unwrap);
        /*foriginal[0] -= (x_efield * charg)*unwrap[0] + (y_efield * charg)*unwrap[1] + (z_efield * charg)*unwrap[2]; //potential energy
        foriginal[1] += f[index][0];
        foriginal[2] += f[index][1];
        foriginal[3] += f[index][2];*/
       
        fsum[0] -= (x_efield )*unwrap[0] + (y_efield )*unwrap[1] + (z_efield )*unwrap[2]; //potential energy, ki jo prispeva ta fix
        fsum[1] += x_efield ; //total force zaradi electric fielda v x y z smeri - kaksna je vsota dodane sile vseh delcev v x y z smeri
        fsum[2] += y_efield ;
        fsum[3] += z_efield ;
        
        //std::cout << " x "<<f[index][0] << " fy "<<f[index][1] << " "<< " z "<<f[index][2] << " type "<<type[index] <<" tag "<<id[index]<< " i "<< index <<" charg "<<charg<<std::endl;
        // ce je prispevek external efield force dodan v potencialno energijo skupno moras dodati fix modifay imefix energy yes
        if (evflag) {
           
          v[0] = (x_efield )*unwrap[0];
          v[1] = (y_efield )*unwrap[1];
          v[2] = (z_efield )*unwrap[2];
          v[3] = (x_efield )*unwrap[1];
          v[4] = (x_efield )*unwrap[2];
          v[5] = (y_efield )*unwrap[2];
         
          v_tally(index,v);
        }
      }
    }
}


/* ---------------------------------------------------------------------- */

void FixAddForceForcePerion::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixAddForceForcePerion::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   potential energy of added force
------------------------------------------------------------------------- */

double FixAddForceForcePerion::compute_scalar()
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

double FixAddForceForcePerion::compute_vector(int n)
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

double FixAddForceForcePerion::memory_usage()
{
  double bytes = 0.0;
  //if (varflag == ATOM) bytes = maxatom*4 * sizeof(double);
  bytes = atom->nmax * 4 * sizeof(double);
  return bytes;
}
