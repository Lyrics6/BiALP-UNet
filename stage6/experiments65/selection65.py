from gated65 import *
NAMES=['base','guard','balanced','joint','recall','boost','area','dots']
def selected(v,cx,z):
    q=protect(v,cx,z)
    # Use moderate dot density and allow more coherent region area.
    return dict(base=q['base'],guard=q['guard'],balanced=q['recommended'],joint=q['recommended_dots']|q['boost_area'],recall=q['recall'],boost=q['boost'],area=q['boost_area'],dots=q['recommended_dots'])

