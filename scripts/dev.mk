#----------------------------------- Utility scripts ----------------------------------#

# Required .PHONY targets
.PHONY: all clean test wip-push

# Make a wip push without triggering the CI
wip-push:
	git add . && git commit -m "wip [no ci]" && git push
