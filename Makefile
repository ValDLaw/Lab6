env:
	pip install python-dotenv

t1:
	python task1.py

t2:
	python3.10 -m task2

c1:
	python3.10 -m checkpoint1

# run all tasks first, then checkpoints
all: t1 t2 c1