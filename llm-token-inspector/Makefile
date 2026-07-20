.PHONY: demo verify guard docker clean

demo:            ## Run the three scenarios (no model required)
	python inspect_prompt.py

verify:          ## Verify flattening against a live Ollama model
	python ollama_capture.py

guard:           ## Smoke-test the token guard
	@echo "hello world" | python token_guard.py --max-tokens 4000 --model gpt-4o-mini
	@python -c "print('word '*3000)" | python token_guard.py --max-tokens 100 || true

docker:
	docker build -t llm-token-inspector .
	docker run --rm llm-token-inspector

clean:
	rm -rf __pycache__ .pytest_cache
