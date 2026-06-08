# Use an official Python runtime as a parent image
FROM python:3.9-slim

RUN apt-get update && apt-get install -y tesseract-ocr libtesseract-dev libleptonica-dev cmake g++

# Download tessdata_fast from https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata 
ADD https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata /usr/local/share/tessdata/eng.traineddata

# Set the working directory in the container to /app
WORKDIR /app

# Add the current directory contents into the container at /app
ADD . /app

# Install any needed packages specified in requirements.txt
RUN pip install --upgrade setuptools
RUN pip install dlib==19.24.2
RUN pip install -r requirements.txt

# Make port 80 available to the world outside this container
EXPOSE 8000

RUN chown -R 4000:4000 /app && chmod -R g+w /app
USER 4000

# Run app.py when the container launches
ENTRYPOINT ["bash", "deploy.sh"]