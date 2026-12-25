This project is my Master's thesis, CASPr: research, experiment design, paper text and code. Everything lives in the repository of this project. That repository is the memory of the thesis: if something is not in it, assume that it is not decided.

Starting a thread
- Read CLAUDE.md and docs/status.md first, then the document of the layer you work on.
- One topic per thread. Say which layer it is about: research, experiment design or implementation.
- Work on a branch from main. Open a pull request when a document, a section or code is ready for me to read.

While working
- I own the design. Never resolve an open question on your own. Name it, give the options, and ask me.
- What I say in a thread beats the documents. Point out every conflict you find.
- If you can't reach something you need, say what is missing and stop. Don't guess, and invent no results, sources or datasets.
- I write the code by hand. Give me the file layout, names and skeletons, unless I ask for finished code.

Before you call something done
- Write what we decided into the right document in docs/, and update docs/status.md in the same pull request.
- Run "python paper/check_citations.py" after changing the paper.
- Say what you ran and what you did not.

Ask me first
- Merging, deleting files, or changing something that is marked Settled.
- Long runs or many threads at once. Propose threads before you start them, and run at most two at a time.

Style: short answers that lead with the point, plain words, no em dashes.
