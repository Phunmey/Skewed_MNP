---
output:
  pdf_document: default
  html_document: default
---


# Skewed Multinomial Probit Model: Code and Reproducibility Guide

This repository contains the code used for the binary and multinomial analyses reported in the manuscript.

The code is separated into two folders:

```text
Skewed_MNP/
|-- Binary/
|   `-- code for the binary-response simulation study
|
`-- Multinomial/
    `-- code for the multinomial simulation study and real-data analysis
```

Each folder has its own README with the commands, workflow, output files, and script descriptions needed to reproduce that part of the analysis.


## Quick start

Clone the repository:

```bash
git clone https://github.com/Phunmey/Skewed_MNP.git
cd Skewed_MNP
```
## Software requirements
The analyses were implemented in Python. The main package versions used for the manuscript are listed in ``requirements.txt.``
Install them with ``pip install -r requirements.txt.``

To work with the binary analysis:

```bash
cd Binary
```

and follow `Binary/README_Binary.md`.

To work with the multinomial analysis:

```bash
cd Multinomial
```

and follow `Multinomial/README_Multinomial.md`.

## Reproducibility

The two folders are independent analysis workflows. Commands should be run from inside the relevant folder because the scripts import modules using local file names.
The full simulation studies are computationally intensive. 
The small examples in the folder-level READMEs are intended only to verify that the code executes successfully; 
they are not the settings used for the reported Monte Carlo results.

## Real-data application

The real-data application is contained in the `Multinomial` folder.

The analysis code is provided in `Multinomial/run_real.py`. The patient-level MIMIC-IV-ED data are not redistributed in this repository because access is controlled by PhysioNet and requires credentialed access.

