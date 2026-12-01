"""Location of jmoraispk/Position-Beam-Prediction, which this project uses but does not contain.

That repository holds the training code of the network (train_test_func.py) and the DeepMIMO data of the early studies
(Gathered_data_DEV). Clone it from https://github.com/jmoraispk/Position-Beam-Prediction and either set the environment
variable POSITION_BEAM_REPO to its folder or put it next to this repository, as a folder named Position-Beam-Prediction.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_REPO = os.path.abspath(os.environ.get('POSITION_BEAM_REPO', os.path.join(HERE, '..', '..', 'Position-Beam-Prediction')))
if not os.path.exists(os.path.join(ORIGINAL_REPO, 'train_test_func.py')):
    raise FileNotFoundError(f'train_test_func.py not found in {ORIGINAL_REPO}: clone '
                            'https://github.com/jmoraispk/Position-Beam-Prediction and set POSITION_BEAM_REPO to its folder')
