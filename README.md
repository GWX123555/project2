markdown
# Project 5: Data Visualization and Classification (Iris Dataset)

## Project Overview
This repository contains the implementation for Project 5. The goal of this project is to visualize the decision boundaries, probabilities, and classification models for the Iris dataset using Logistic Regression and Matplotlib. 

The project covers four main visualization tasks:
1. **2D Decision Regions:** Plotting predicted class regions on a 2D plane.
2. **3D Decision Plane:** Visualizing the 3D hyperplane where P(virginica) = 0.5.
3. **3D Probability Probes:** Mapping predicted probabilities onto a 3D grid.
4. **Combined View (Extension):** Overlaying the decision plane and probability probes on the same 3D axes.

## Repository Structure

```text
├── data/                       # Folder containing the Iris dataset
├── outputs/                    # Folder where generated plots are saved
├── task-sources/               # Folder containing required helper code
├── main.py                     # Main script to run the visualizations
├── tasks.py                    # Core implementation of the plotting tasks
├── task4_extension.py          # Implementation of the combined 3D view (Task 4)
├── requirements.txt            # Required Python packages
└── README.md                   # Project documentation (this file)

```
Prerequisites & Installation
To reproduce the results, you need to have Python 3 installed.

Clone this repository to your local machine:

```bash
git clone https://github.com/GWX123555/project2.git
cd project2
```
(Optional but recommended) Create a virtual environment:

```bash
python -m venv venv
# On Windows use: venv\Scripts\activate
# On Mac/Linux use: source venv/bin/activate
```
Install the required packages:

```bash
pip install -r requirements.txt
```
How to Run
Ensure that you are in the root directory of the project. Run the main script:

```bash
python main.py
```
Upon successful execution, all generated images (including the 2D regions and 3D combined views) will be automatically saved in the outputs/ directory.
