with open('advanced_model_script.py', 'r') as f:
    code = f.read()

bad_code = '''    for idx in sorted(all_oos.keys()):
        feats = [all_oos[idx].get(k, 0) for k in ['Ridge','RF','XGB','ETS']]
        if len(feats) == 4:
            stack_X.append(feats)
            stack_y.append(targets[idx])'''

good_code = '''    for idx in sorted(all_oos.keys()):
        feats = [all_oos[idx].get(k, 0) for k in ['Ridge','RF','XGB','ETS']]
        if len(feats) == 4 and idx in targets:
            stack_X.append(feats)
            stack_y.append(targets[idx])'''

code = code.replace(bad_code, good_code)

with open('advanced_model_script.py', 'w') as f:
    f.write(code)
print("Fix applied successfully.")
