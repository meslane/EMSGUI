# Context
The purpose of this project is to provide a GUI wrapper and user interface to the OpenEMS FDTD electromagnetic field solver, with the goal of users being able to create and modify simulation geometry, define material properties, set up simulations, and view results inside the application.

# Operation Guide
All code in this repo must be run within the virtual environment, ex by calling: `.\emsgui\Scripts\python.exe foo`.

# README Considerations for Agents
The **Virtual Environment** and **OpenEMS Install** sections and intended for the benefit of human readers. Agents are not expected to run these steps themselves. Please track any dependancies you add during development as specified in the **Dependancies** section.

# Styleguide
Your priorities for writing good maintainable code should be as follows, in order:

1. Human readability
2. Small code size

Brevity is the soul of wit, a genius admires simplicity, less is more, etc. Make a signifigant effort to write as little code as possible to accomplish your task.

## Pylint
All your code must pass the pylint linter before it can be pushed. You should proactively write code that you expect to pass linting. Check the .pylintrc file to see the specific rules modifications for this repo. If you think that a pylint rule doesn't make sense or conflicts with the mandate to write small, maintainable code, raise it with the user and let them decide if it should be modified.

# Off-Limits Files
Under no circumstances are you allowed to edit the following files in this repo:

- AGENTS.md
- .pylintrc
- .pre-commit-config.yaml
- .git/\*
- .gitignore