test:
	python3 -m unittest discover -s tests

eval:
	python3 scripts/run_eval.py --enforce-thresholds

serve:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

dataset:
	python3 scripts/generate_eval_dataset.py
