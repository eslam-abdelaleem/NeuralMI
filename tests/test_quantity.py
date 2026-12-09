"""Each quantity is declared once, in QUANTITIES (neural_mi/analysis/quantity.py).

The offsets of each quantity at chosen times are those that its named function built before the registry
held them. A request for a quantity is checked against its kind. The modes read their quantity from the
registry, so their terms, their names and their figures follow from it.
"""
import pytest

from neural_mi.analysis.modes import MODES
from neural_mi.analysis.quantity import QUANTITIES, Quantity, resolve_quantity

# The offsets that the named functions built before the registry held them: (kind, arguments, offsets).
OFFSETS = [
    ('active_information_storage', (2,), {'A': [('x', -2), ('x', -1)], 'B': [('x', 0)]}),
    ('active_information_storage', (2, 2), {'A': [('x', -2), ('x', -1)], 'B': [('x', 0), ('x', 1)]}),
    ('predictive_information', (2,), {'A': [('x', -2), ('x', -1)], 'B': [('x', 0), ('x', 1)]}),
    ('cross_predictive_information', (2,), {'A': [('x', -2), ('x', -1)], 'B': [('y', 0), ('y', 1)]}),
    ('instantaneous_mi', (), {'A': [('x', 0)], 'B': [('y', 0)]}),
    ('mi_rate', (2, 1), {'A': [('x', -1), ('x', 0), ('x', 1)], 'B': [('y', 0)], 'C': [('y', -2), ('y', -1)]}),
    ('mi_rate', (0, 1), {'A': [('x', -1), ('x', 0), ('x', 1)], 'B': [('y', 0)]}),
    ('instantaneous_exchange', (2,),
     {'A': [('x', 0)], 'B': [('y', 0)], 'C': [('x', -2), ('x', -1), ('y', -2), ('y', -1)]}),
    ('instantaneous_exchange', (0,), {'A': [('x', 0)], 'B': [('y', 0)]}),
    ('directed_information_rate', (2,),
     {'A': [('x', -2), ('x', -1), ('x', 0)], 'B': [('y', 0)], 'C': [('y', -2), ('y', -1)]}),
    ('directed_information_rate', (0,), {'A': [('x', 0)], 'B': [('y', 0)]}),
    ('transfer_entropy', (2,), {'A': [('x', -2), ('x', -1)], 'B': [('y', 0)], 'C': [('y', -2), ('y', -1)]}),
    ('transfer_entropy_reverse', (2,), {'A': [('y', -2), ('y', -1)], 'B': [('x', 0)], 'C': [('x', -2), ('x', -1)]}),
]


@pytest.mark.parametrize('name, arguments, offsets', OFFSETS)
def test_the_offsets_of_a_kind_are_those_of_its_named_function(name, arguments, offsets):
    assert QUANTITIES[name].offsets(*arguments) == offsets


def test_conditional_transfer_entropy_folds_the_past_of_w_into_the_conditioning_set():
    assert QUANTITIES['transfer_entropy'].offsets(2, 1, conditioned_on_w=True)['C'] == [
        ('y', -2), ('y', -1), ('w', -2), ('w', -1)]


def test_the_terms_keep_their_keys_signs_and_order():
    """The columns of a result come from the keys of the terms."""
    def terms(kind):
        return [(term.key, term.raw, term.sign) for term in kind.terms]
    assert {name: terms(QUANTITIES[name]) for name in ('conditional', 'interaction', 'transfer_entropy')} == {
        'conditional': [('mi_xw_y', 'raw_xw_y', 1), ('mi_w_y', 'raw_w_y', -1)],
        'interaction': [('mi_xw_y', 'raw_xw_y', 1), ('mi_x_y', 'raw_x_y', -1), ('mi_w_y', 'raw_w_y', -1)],
        'transfer_entropy': [('i_xypast_yfuture', 'raw_xypast_yfuture', 1),
                             ('i_ypast_yfuture', 'raw_ypast_yfuture', -1)],
    }
    assert terms(QUANTITIES['transfer_entropy_reverse']) == [('i_yxpast_xfuture', 'raw_yxpast_xfuture', 1),
                                                             ('i_xpast_xfuture', 'raw_xpast_xfuture', -1)]
    # The joint term reads the pair in the order of its difference: the conditioning set comes second.
    assert QUANTITIES['conditional'].joint_term.x == ('x', 'w')
    assert QUANTITIES['interaction'].joint_term.x == ('w', 'x')


def test_a_figure_shows_the_terms_of_conditional_mi_and_interaction_information():
    assert QUANTITIES['conditional'].components == (('mi_xw_y', 'I(X,W;Y)'), ('mi_w_y', 'I(W;Y)'))
    assert QUANTITIES['interaction'].components == (
        ('mi_xw_y', 'I(X,W;Y)'), ('mi_x_y', 'I(X;Y)'), ('mi_w_y', 'I(W;Y)'))
    assert QUANTITIES['transfer_entropy'].components == ()


def test_an_estimate_of_several_terms_shows_the_figure_of_its_kind():
    """An estimate runs every quantity. A quantity of several terms shows its terms, or its two directions for
    transfer entropy, in place of a training curve, and ranks no configurations."""
    from neural_mi.analysis.modes import view_of
    assert MODES.keys() == {'estimate', 'lag', 'precision', 'pairwise', 'dimensionality'}
    assert view_of('estimate')['figure'] == 'training' and view_of('estimate')['ranks']
    for name, figure, summary in (('conditional', 'components', None), ('interaction', 'components', None),
                                  ('transfer_entropy', 'directions', 'directions')):
        view = view_of('estimate', QUANTITIES[name])
        assert (view['figure'], view['summary'], view['overlay'], view['ranks']) == (figure, summary, None, False)
        assert view_of('estimate', QUANTITIES[name], rigorous=True)['figure'] == 'extrapolation'
    assert view_of('lag', QUANTITIES['conditional'])['figure'] == 'axis_curve'


def test_every_kind_names_its_joint_term_and_its_reverse():
    for kind in QUANTITIES.values():
        assert kind.joint_term in kind.terms, kind.name
        assert kind.reverse is None or QUANTITIES[kind.reverse].reverse == kind.name, kind.name


def test_a_request_takes_the_defaults_of_its_kind():
    kind, parameters = resolve_quantity(Quantity('transfer_entropy', history_window=5))
    assert kind is QUANTITIES['transfer_entropy']
    assert parameters == {'history_window': 5, 'prediction_horizon': 1, 'stride': 1, 'bidirectional': False}
    assert resolve_quantity('conditional') == (QUANTITIES['conditional'], {})


@pytest.mark.parametrize('request_, match', [
    (Quantity('entropy'), "Unknown quantity 'entropy'"),
    (Quantity('mi_rate', h=2), "needs the parameter half_width"),
    (Quantity('mi', k=2), "takes no parameter k"),
    (Quantity('predictive_information', k=0), "k"),
])
def test_a_request_that_the_kind_cannot_take_is_refused(request_, match):
    with pytest.raises(ValueError, match=match):
        resolve_quantity(request_)
