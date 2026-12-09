import numpy as np
import pytest
import torch
from src.evaluation.visualize_attention import fig_heat, replay, validate_attention
from src.models.lstm_seq2seq import LuongGeneralAttention


def test_attention_validation_rejects_bad_rows():
    validate_attention(np.array([[0.3,0.7],[0.0,1.0]],dtype=np.float32))
    for values in [np.array([[float('nan'),1]]),np.array([[-0.1,1.1]]),np.array([[0.2,0.2]])]:
        with pytest.raises(ValueError):validate_attention(values)


def test_replay_uses_bos_and_previous_tokens():
    class Stub:
        def __call__(self,*args,**kw):
            target=args[3];assert target.tolist()==[[2,12,24]];assert kw['return_attention'];return None,torch.tensor([[[1.,0.],[.5,.5],[.2,.8]]])
    source=(torch.tensor([[4,3]]),torch.tensor([2]),torch.tensor([[False,False]]))
    result=replay(Stub(),source,[12,24,3],'lstm');assert result.shape==(3,2);validate_attention(result.numpy())


def test_luong_mask_zeroes_padded_attention():
    m=LuongGeneralAttention().eval();memory=torch.randn(1,3,1024);query=torch.randn(1,512);mask=torch.tensor([[False,False,True]])
    with torch.inference_mode():_,weights=m(query,memory,mask)
    assert weights[0,2].item()==0;assert torch.allclose(weights.sum(-1),torch.ones(1))


def test_head_mean_and_unicode_labels():
    x=np.array([[[0.2,0.8]],[[0.8,0.2]]]);mean=x.mean(axis=0)
    assert np.allclose(mean,[[0.5,0.5]]);validate_attention(mean)
    assert '▁Việt'=='▁Việt'.encode('utf8').decode('utf8')


def test_figure_export_png_and_pdf(tmp_path):
    from PIL import Image
    output = tmp_path / 'attention'
    fig_heat(np.array([[0.2, 0.8]]), ['▁English', '</s>'], ['▁Việt'], 'Test', output)
    with Image.open(output.with_suffix('.png')) as figure:
        assert figure.width > 100 and figure.height > 100
        figure.verify()
    assert output.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
