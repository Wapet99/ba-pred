import unittest
from unittest.mock import patch, Mock, mock_open
import cli

class TestSimpleMode(unittest.TestCase):
    # Test that passing a link to a non-file raises "Image not found"
    @patch("cli.os.path.isfile", return_value=False)
    def test_image_not_found(self, mock_isfile):
        with patch("builtins.print") as mock_print:
            cli.simple_mode("nonexistent_image.png")
            mock_print.assert_called_with("Image not found, make sure to use .png")

    # Test communication with backend
    @patch("cli.os.path.isfile", return_value=True)
    @patch("cli.open", new_callable=mock_open, read_data=b"fake image data")
    @patch("cli.requests.post")
    def test_image_found_and_backend_success(self, mock_post, mock_file, mock_isfile):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"prediction": "Sample prediction"}
        mock_post.return_value = mock_response

        with patch("builtins.print") as mock_print:
            cli.simple_mode("tests/test_image.png")

            # Ensure POST was called with proper args
            mock_post.assert_called_once()
            args, kwargs = mock_post.call_args

            # Check file was sent
            self.assertIn("files", kwargs) # Check that files is one of the kwargs in the post
            self.assertIn("image", kwargs["files"]) # Check that the files kwarg contains image

            # Check correct message was printed
            mock_print.assert_any_call("Loading image now")
            mock_print.assert_any_call("Prediction result: Sample prediction")

    # Test using directory as input
    @patch("cli.os.path.isdir", return_value=True)
    @patch("cli.os.walk")
    @patch("cli.open", new_callable=mock_open, read_data=b"fake image data")
    @patch("cli.requests.post")
    def test_directory_with_multiple_images(self, mock_post, mock_file, mock_walk, mock_isdir):
        mock_walk.return_value = [
            ("test_images", [], ["image1.png", "image2.PNG", "not_an_image.txt", "image3.png"])
        ]

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"prediction": "Sample prediction"}
        mock_post.return_value = mock_response

        expected_files = ["image1.png", "image2.PNG", "image3.png"]
        with patch("builtins.print") as mock_print:
            cli.simple_mode("test_images")

            # You should expect 3 calls to POST for 3 valid .png files
            self.assertEqual(mock_post.call_count, 3)

            # Optionally, inspect the args for each call
            for filename in expected_files:
                mock_print.assert_any_call(f"Loading {filename} now")
                mock_print.assert_any_call("Prediction result: Sample prediction")


if __name__ == "__main__":
    unittest.main()