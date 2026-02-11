Hello, this file is structured as following 
1. Project overview 
2. Methodology 
3. Algorithms implemented
4. Accuracy assessment
5. Tools used
6. How to Run


1. Project Overview 

this is a web-based application built with Streamlit for supervised image classification using  
- Minimum Distance to Mean
- Parallelepiped Classifier
 and compares classification results. the application allows for adding of more training pixels and display the new difference in classification result as well, thus illustrating the performance of two above mentioned fundamental classification methods
 The application requires users to upload three individual single-band GeoTIFF files (e.g., Landsat bands 4, 3, and 2). These bands are internally stacked to create a multispectral composite for classification. users have to draw polygons for training samples directly on the image.


2. Methodology > System Workflow

The application follows a structured supervised classification workflow:
	1.	Upload multispectral Landsat bands (GeoTIFF format).
	2.	Stack selected bands and generate a preview image.
	3.	Draw training polygons interactively using the graphical interface.
	4.	Extract pixel values from the selected polygons.
	5.	Compute class statistics (mean, minimum, and maximum spectral values).
	6.	Run classification algorithms (Minimum Distance to Mean and Parallelepiped).
	7.	Evaluate classification results.
	8.	Add additional training data if necessary and re-run classification.
	9.	Export classified output as GeoTIFF.

3. Algorithms Implemented

3.1 Minimum Distance to Mean (MDM)

Minimum Distance to Mean is one of the simplest supervised classification techniques.

Steps:
	1.	Compute the mean spectral vector for each class using training data.
	2.	For each pixel, compute the Euclidean distance to every class mean.
	3.	Assign the pixel to the class with the minimum distance.

Mathematically, a pixel X is assigned to class C_i if:

d(X, m_i) ≤ d(X, m_j) for all j

where
m_i = mean vector of class i
d = Euclidean distance

This classifier assumes classes are separable in feature space based on distance to their centroid.

3.2 Parallelepiped Classifier

The Parallelepiped classifier is a threshold-based supervised classifier.

Steps:
	1.	Determine the minimum and maximum values for each band in every class using training samples.
	2.	Define a multidimensional decision region (box) for each class.
	3.	A pixel is assigned to a class only if its feature vector lies within all band-wise thresholds of that class.

Pixels that do not fall inside any class boundary remain unclassified.

This method is computationally simple but may produce unclassified pixels or overlapping class assignments depending on threshold ranges.

4. Accuracy Assessment

Classification accuracy is evaluated using ground truth samples whose true class labels are known.

A confusion matrix is constructed to compare:
	•	Actual class labels
	•	Predicted class labels

From the confusion matrix, the following metrics are derived:

Overall Accuracy
Number of correctly classified samples divided by total samples.

Producer’s Accuracy (Omission Error)
For each class:
Number of correctly classified samples of that class divided by total reference samples of that class.

User’s Accuracy (Commission Error)
For each class:
Number of correctly classified samples of that class divided by total samples assigned to that class.

Kappa Coefficient
A statistical measure that accounts for agreement occurring by chance.

5. Tools and Libraries Used

NumPy
Used for numerical computation, matrix operations, distance calculations, and spectral vector processing.

Rasterio
Used to read and write GeoTIFF files while preserving spatial metadata.

Matplotlib
Used to generate consistent color maps for classified outputs and visualization of results.

Pillow (PIL) / Tifffile / ImageIO
Used for image handling and preview generation.

Streamlit
Used to build the interactive graphical interface, including file upload, polygon drawing, classification execution, and visualization of outputs.

Landsat Imagery
Multispectral satellite imagery used as input data for supervised classification.

6. To run the project 
you need Python 3.10, as I have used streamlit. \
step 1: Install Anaconda or Miniconda (if not already installed).
Step 2: Create a new environment : conda create -n landsat_env python=3.10
                                   conda activate landsat_env

Step 3: Install required libraries : pip install -r requirements.txt
Step 4: Start the application : streamlit run main.py

Step 5: Open in browser : The terminal will show a local URL (for example http://localhost:8501). Open that link in your browser.


Author: Manas Avinashe
Centre for Resources engineering 
Indian Institute of Technology Bombay 
