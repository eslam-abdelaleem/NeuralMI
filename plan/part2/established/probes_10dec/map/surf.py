import inspect, dataclasses, neural_mi as nmi
for n in ['mi','conditional_mi','active_information_storage','predictive_information','cross_predictive_information','transfer_entropy','conditional_transfer_entropy','interaction_information','mi_rate','instantaneous_exchange','directed_information_rate','custom_quantity','dimensionality','coding_precision']:
    print(n, str(inspect.signature(getattr(nmi,n)))[:900])
for g in ['Preprocessing','Model','Training','Evaluation','Split','Estimator','Output','Rigorous','Permutation','Continuous','Spikes','Categorical']:
    c=getattr(nmi,g)
    try: print(g, [f.name for f in dataclasses.fields(c)])
    except Exception as e: print(g, inspect.signature(c))
print(sorted(nmi.__all__))
