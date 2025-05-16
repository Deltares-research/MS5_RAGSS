import pytest
import os
from unittest.mock import patch
from ms5_ragss.APIs.geolabsuite_api_helper import GeolabSuiteApi


class TestGeolabSuiteApi:

    @patch("requests.get")
    def test_get_data_with_project_number(self, mock_get):
        # Mock successful response
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = '{"data": "mocked data"}'

        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"projectNumber": "340800"})

        assert response == {"data": "mocked data"}
        mock_get.assert_called_with(
            f"{api.api_route}/geodata", params={"projectNumber": "340800"}, verify=False
        )

    @patch("requests.get")
    def test_get_data_with_date_range(self, mock_get):
        # Mock successful response
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = '{"data": "mocked data"}'

        api = GeolabSuiteApi()
        response = api.get_metadata(
            "geodata", params={"dateFrom": "01-01-2010", "dateTo": "31-12-2024"}
        )

        assert response == {"data": "mocked data"}
        mock_get.assert_called_with(
            f"{api.api_route}/geodata",
            params={"dateFrom": "01-01-2010", "dateTo": "31-12-2024"},
            verify=False,
        )

    @patch("requests.get")
    def test_get_data_with_bounding_box(self, mock_get):
        # Mock successful response
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = '{"data": "mocked data"}'

        api = GeolabSuiteApi()
        bounding_box = "2.0,[(0.0,20.0),(20.0,20.0),(20.0,0.0),(0.0,0.0)]"
        response = api.get_metadata("geodata", params={"boundingBox": bounding_box})

        assert response == {"data": "mocked data"}
        mock_get.assert_called_with(
            f"{api.api_route}/geodata",
            params={"boundingBox": bounding_box},
            verify=False,
        )

    @patch("requests.get")
    def test_get_data_with_soil_type(self, mock_get):
        # Mock successful response
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = '{"data": "mocked data"}'

        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"soilType": "zand"})

        assert response == {"data": "mocked data"}
        mock_get.assert_called_with(
            f"{api.api_route}/geodata", params={"soilType": "zand"}, verify=False
        )

    @patch("requests.get")
    def test_get_data_with_test_type(self, mock_get):
        # Mock successful response
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = '{"data": "mocked data"}'

        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"testType": "DS"})

        assert response == {"data": "mocked data"}
        mock_get.assert_called_with(
            f"{api.api_route}/geodata", params={"testType": "DS"}, verify=False
        )

    @patch("requests.get")
    def test_get_data_with_phase(self, mock_get):
        # Mock successful response
        mock_get.return_value.status_code = 200
        mock_get.return_value.text = '{"data": "mocked data"}'

        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"phase": "TABLAB_PDF"})

        assert response == {"data": "mocked data"}
        mock_get.assert_called_with(
            f"{api.api_route}/geodata", params={"phase": "TABLAB_PDF"}, verify=False
        )


class TestGeolabSuiteApiWithoutMock:

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_data_with_project_number(self):
        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"projectNumber": "340800"})
        assert response is not None
        assert isinstance(response, list)

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_data_with_date_range(self):
        api = GeolabSuiteApi()
        response = api.get_metadata(
            "geodata", params={"dateFrom": "01-01-2013", "dateTo": "09-03-2024"}
        )

        assert response is not None
        assert isinstance(response, list)

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_data_with_bounding_box(self):
        api = GeolabSuiteApi()
        bounding_box = "2.0,[(0.0,20.0),(20.0,20.0),(20.0,0.0),(0.0,0.0)]"
        response = api.get_metadata("geodata", params={"boundingBox": bounding_box})

        assert response is not None
        assert isinstance(response, list)

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_data_with_soil_type(self):
        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"soilType": "zand"})

        assert response is not None
        assert isinstance(response, list)

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_data_with_test_type(self):
        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"testType": "DS"})

        assert response is not None
        assert isinstance(response, list)

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_data_with_phase(self):
        api = GeolabSuiteApi()
        response = api.get_metadata("geodata", params={"phase": "TABLAB_PDF"})

        assert response is not None
        assert isinstance(response, list)

    @pytest.mark.skipif(
        "GITHUB_ACTIONS" in os.environ,
        reason="Skip test on GitHub Actions, you can run it locally.",
    )
    def test_get_files_from_metadata(self):
        api = GeolabSuiteApi()
        # send an actual request to the API
        metadata = api.get_metadata("geodata", params={"projectNumber": "340800"})
        # check if the metadata is not empty
        assert metadata is not None
        assert isinstance(metadata, list)
        files = api.files_from_metadata(metadata, "tests/test_output")
        # check the length is 13
        assert len(files) == 13
        # check if the files are in the output folder
        for file in files.values():
            assert os.path.exists(file)
