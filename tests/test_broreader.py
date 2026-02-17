from geodatareader.BroReader import read_BRO


def test_read_cpts_from_bro():
    location = [117769, 439304]
    radius_distance = 0.25  # in km
    c = read_BRO.read_cpts(
        location, radius_distance, output_dir="cpts", interpret_cpt=False
    )
    assert c is not None
