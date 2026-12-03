# Accelerated discovery of topological metals for nanoscale interconnects

Dataset DOI: [10.5061/dryad.12jm63zb7](10.5061/dryad.12jm63zb7)

## Description of the data and file structure

### Files and variables

#### File: NanowireData.xlsx

**Description:** Data table containing extract surface transmission as a function of geometry and doping. Computed surface energies are also included. Used to train regression model. 

##### Variables

* Compound + Transmission Direction/Surface: Chemical formula and geometry of nanowire for computations
* Surface energy: Computed surface energy in eV/Å^2^
* Ef: Doping of Fermi energy in eV
* Normalized Surface Transmission: Extracted value of surface transmission in units of (e^2^/h)/H where H is the height of the nanowire as detailed in Fig. 1. of the accompanying manuscript. 

#### File: Interconnect_Results_Summary.html

**Description:** Interactive scatter plot of data in NanowireData.csv points are colored by the metric detailed in Fig. 5 of the accompanying manuscript.

#### File: NanowireData.pdf

**Description:** PDF version of data in NanowireData.csv

#### File: SM_Results.pdf

**Description:**  PDF containing crystal structure image, lattice constants and nanowire transmission scaling as a function of thickness for extraction of surface transmission for each material screened.
