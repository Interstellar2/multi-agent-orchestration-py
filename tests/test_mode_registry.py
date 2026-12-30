"""P2: 模式注册表"""
ALL_MODES = {"intent", "semantic", "supervisor", "single_loop"}


def test_registry_contains_all_modes(law_system):
    assert set(law_system.modes.keys()) == ALL_MODES


def test_every_mode_has_description(law_system):
    for name, strategy in law_system.modes.items():
        assert strategy.name == name
        assert strategy.description, f"模式 {name} 缺少描述"
