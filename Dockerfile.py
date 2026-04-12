# 1. Get a fresh "box" that already has Python installed
FROM python:3.10-slim

# 2. Create a working folder inside the box
WORKDIR /app

# 3. Copy your list of required libraries into the box
COPY requirements.txt .

# 4. Install those libraries inside the box
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your Python code and your Model into the box
COPY . .

# 6. Open a port so the box can talk to the outside world
EXPOSE 8000

# 7. The command to turn the server on
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]