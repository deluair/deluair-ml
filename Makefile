.PHONY: list verify test check

list:
	@python3 -c 'import json; d=json.load(open("CATALOG.json")); print("\n".join(f"{e[\"name\"]:24s}  {e[\"path\"]}" for e in d["engines"]))'

verify:
	@sh scripts/verify.sh

test:
	@test -n "$(ENGINE)" || (echo "Usage: make test ENGINE=<engine-name>" && exit 1)
	@cd "engines/$(ENGINE)" && cargo test --workspace

check:
	@test -n "$(ENGINE)" || (echo "Usage: make check ENGINE=<engine-name>" && exit 1)
	@cd "engines/$(ENGINE)" && cargo check --workspace --all-targets
