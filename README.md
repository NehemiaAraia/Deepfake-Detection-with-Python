<p align="center">
  <h1 align="center">Deepfake Detection with Python</h1>
  <p align="center">
    For this project, I built a deepfake detection pipeline using Python, OpenCV, NumPy, and scikit-image. It automatically extracts frames from real and manipulated videos, compares them using MSE and SSIM to measure visual similarity, and highlights the most different frames, making it easier to distinguish authentic footage from potentially manipulated content.<br />
  </p>
</p>

## Features


- **TensorFlow**
- **Python**
- **NumPy**
- **OpenCV**
- **Matplotlib**
- **MTCNN**
- **Scikit-image**


## Step 1.
To begin this project, I set up a clean project structure with code/, data/, and out/frames folders to separate scripts, input videos, and generated frames. I then created a virtual environment to isolate dependencies and installed the required Python libraries, including OpenCV, NumPy, Matplotlib, and scikit-image. I also installed TensorFlow and MTCNN to support face-only deepfake detection.



## Step 2.
I then used a Python script that uses OpenCV to read both the real and manipulated videos. The script automatically extracts frames at a set interval, converts them to grayscale, and resizes them to a standard size to ensure frame-by-frame alignment. This allowed me to normalize both videos and prepare them for fair comparison.

<img width="1195" height="794" alt="Screenshot 2025-09-16 at 11 20 41 PM" src="https://github.com/user-attachments/assets/a3fe0303-2966-4e77-b613-7d3da1964571" />


## Step 3. 
After extracting the frames, the script compared each frame pair using MSE and SSIM. These calculations used NumPy for the pixel-level math and scikit-image for SSIM scoring, giving a clear numerical picture of how similar or different the two videos were frame by frame.



## Step 4.
I also enabled face-only detection using MTCNN with a TensorFlow backend. This step focused the comparison on the face regions, which are the areas most likely to be manipulated, making the results more accurate for detecting deepfake content.



# Step 5.
The script then automatically sorted the results and used Matplotlib to display the most different frames side by side. This visual output made it easy to review where the differences occurred and to see the manipulated parts of the video.


<img width="913" height="572" alt="Screenshot 2025-09-16 at 11 22 29 PM" src="https://github.com/user-attachments/assets/f86b1f3c-52e2-4794-8bb7-381a4b61fc80" />




# Step 6.
Lastly, I tested the project with multiple video pairs. The output highlighted the frames with the biggest differences and clearly indicated which video was most likely fake, making the solution practical for quickly identifying and reviewing deepfakes.
