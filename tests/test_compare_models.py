import csv
import pytest
from src.evaluation.compare_models import compare,load_history


def test_comparison_math_and_zero_baseline():
    assert compare(30,25)=={'absolute':5,'relative_percent':pytest.approx(20)}
    assert compare(1,0)['relative_percent'] is None


def test_training_log_missing_and_epoch_validation(tmp_path):
    path=tmp_path/'metrics.csv';assert load_history(path) is None
    path.write_text('epoch,val_loss\n1,3.1\n3,2.2\n',encoding='utf8')
    with pytest.raises(ValueError,match='not consecutive'):load_history(path)
