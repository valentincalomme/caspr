#----------------------------------- Utility scripts ----------------------------------#

# Make a wip push without triggering the CI
.PHONY: wip-push
wip-push:
	git add . && git commit -m "wip [no ci]" && git push
