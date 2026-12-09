import numpy as np
import pytest
from src.evaluation.render_position_attention import draw, position_labels, position_matrix


def test_labels_and_mean_without_changing_weights():
    xs, ys = position_labels([42, 8, 3], [12, 15, 3])
    assert xs == ['S1', 'S2', 'EOS']
    assert ys == ['T1', 'T2', 'EOS']
    x = np.array([[[.2,.3,.5]], [[.4,.2,.4]]]); before=x.copy()
    assert np.allclose(position_matrix(x), [[.3,.25,.45]])
    assert np.array_equal(x,before)


@pytest.mark.parametrize('src,tgt', [([3,7],[9,3]),([7,3],[0,3]),([7,3],[3,9])])
def test_labels_reject_invalid_special_positions(src,tgt):
    with pytest.raises(ValueError): position_labels(src,tgt)


def test_draw_preserves_values_order_and_no_interpolation():
    import matplotlib.pyplot as plt
    values=np.array([[.1,.9],[.8,.2]])
    fig,ax=plt.subplots()
    im=draw(ax,values,['S1','EOS'],['T1','EOS'],'position-only')
    assert np.array_equal(np.asarray(im.get_array()),values)
    assert im.get_interpolation()=='nearest'
    assert im.get_clim()==(0,1)
    plt.close(fig)
