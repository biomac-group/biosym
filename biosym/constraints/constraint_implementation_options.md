### Part 1: More constraints, sparser jacobians

- Dynamics: Can be implicit (Kane, RNEA, ABA)
- Additional constraints necessary:
    - GC model
    - Actuator model
- More states needed: 
    - External forces & joint moments

### Part 2: Less constraints, sparser jacobians
- Dynamics formulation: First run GC model's and actuator models' ``forward`` functions, then run (Kane's, RNEA, or ABA) equations as constraints
- Intermediate variables do not need to be saved.