# LAMMPS Input File (License CC BY 4.0)
# By Simon Gravelle, Jacob R. Gissinger, and Axel Kohlmeyer  
# The DOI will be added upon publication
# Find more on GitHub: https://github.com/lammpstutorials

group H2O  type 1 2
group Na   type 3
group Cl   type 4
group ions type 3 4
group fluid type 1 2 3 4

# --- DNA / SPD ---
group dna  type 5:31
group spd  type 32:37

# --- useful combined groups ---
group fluid_spd type 1 2 3 4 32 33 34 35 36 37
#group anal type 3 4 5:31
