"""
Test file for the Hugging Face-based geological image analysis functions.
"""

import pytest
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os

# Import the functions to test
from ms5_ragss.data_processing.extract_images_from_prompt import (
    sort_files_relevant_to_topic_hf,
    load_and_analyze_caption_db
)


class TestHuggingFaceGeologicalAnalysis:
    
    def test_sort_files_relevant_to_topic_hf_basic(self):
        """Test basic functionality of the HF-based sorting function."""
        
        # Mock the Hugging Face models
        with patch('ms5_ragss.data_processing.extract_images_from_prompt.BlipProcessor') as mock_processor_class, \
             patch('ms5_ragss.data_processing.extract_images_from_prompt.BlipForConditionalGeneration') as mock_model_class, \
             patch('ms5_ragss.data_processing.extract_images_from_prompt.SentenceTransformer') as mock_sentence_class, \
             patch('ms5_ragss.data_processing.extract_images_from_prompt.Path') as mock_path, \
             tempfile.TemporaryDirectory() as temp_dir:
            
            # Setup mock objects
            mock_processor = Mock()
            mock_model = Mock()
            mock_sentence_model = Mock()
            
            mock_processor_class.from_pretrained.return_value = mock_processor
            mock_model_class.from_pretrained.return_value = mock_model
            mock_sentence_class.return_value = mock_sentence_model
            
            # Mock the model's to() method
            mock_model.to.return_value = mock_model
            
            # Mock file discovery
            mock_source = Mock()
            mock_path.return_value = mock_source
            mock_source.rglob.side_effect = lambda pattern: {
                "*.jpeg": [Path("test1.jpeg"), Path("test2.jpeg")],
                "*.jpg": [],
                "*.png": []
            }.get(pattern, [])
            
            # Mock image processing
            with patch('ms5_ragss.data_processing.extract_images_from_prompt.Image') as mock_image, \
                 patch('builtins.open', create=True) as mock_open:
                
                # Mock image loading and processing
                mock_img = Mock()
                mock_image.open.return_value = mock_img
                mock_img.convert.return_value = mock_img
                
                mock_processor.return_value = {"input_ids": "mocked"}
                mock_model.generate.return_value = ["mocked_output"]
                mock_processor.decode.return_value = "geological cross-section showing rock layers"
                
                # Mock sentence transformer
                mock_sentence_model.encode.side_effect = lambda x: [
                    [0.1, 0.2, 0.3] if isinstance(x, list) else [0.4, 0.5, 0.6]
                ]
                
                # Mock cosine similarity
                with patch('ms5_ragss.data_processing.extract_images_from_prompt.cosine_similarity') as mock_cosine:
                    mock_cosine.return_value = [[0.8, 0.6, 0.4]]  # High similarity for testing
                    
                    # Test the function
                    target_descriptions = [
                        "geological cross-section",
                        "rock layers diagram", 
                        "stratigraphic column"
                    ]
                    
                    result = sort_files_relevant_to_topic_hf(
                        source_folder="test_folder",
                        target_descriptions=target_descriptions,
                        threshold=0.3,
                        save_caption_db=False
                    )
                    
                    # Assertions
                    assert isinstance(result, dict)
                    # Should find relevant images since similarity is 0.8 > 0.3
                    assert len(result) > 0
                    
                    # Check structure of returned data
                    for img_path, data in result.items():
                        assert "caption" in data
                        assert "similarities" in data
                        assert "max_similarity" in data
                        assert "best_match_idx" in data
                        assert "best_match_description" in data
    
    def test_load_and_analyze_caption_db(self):
        """Test loading and analyzing existing caption database."""
        
        # Create a temporary caption database
        test_caption_db = {
            "image1.jpg": {
                "caption": "geological cross-section with sedimentary layers",
                "path": "image1.jpg"
            },
            "image2.jpg": {
                "caption": "landscape photo of mountains",
                "path": "image2.jpg"
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(test_caption_db, f)
            temp_db_file = f.name
        
        try:
            with patch('ms5_ragss.data_processing.extract_images_from_prompt.SentenceTransformer') as mock_sentence_class, \
                 patch('ms5_ragss.data_processing.extract_images_from_prompt.cosine_similarity') as mock_cosine:
                
                # Setup mocks
                mock_sentence_model = Mock()
                mock_sentence_class.return_value = mock_sentence_model
                mock_sentence_model.encode.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
                mock_cosine.return_value = [[0.9, 0.2]]  # High similarity for first description
                
                # Test the function
                target_descriptions = [
                    "geological formation with rock layers",
                    "mountain landscape view"
                ]
                
                result = load_and_analyze_caption_db(
                    temp_db_file,
                    target_descriptions,
                    threshold=0.5
                )
                
                # Assertions
                assert isinstance(result, dict)
                assert len(result) > 0  # Should find at least one match
                
                # Check that geological image was matched (high similarity)
                geological_matches = [
                    data for data in result.values() 
                    if "geological" in data.get("caption", "").lower()
                ]
                assert len(geological_matches) > 0
        
        finally:
            # Clean up temporary file
            os.unlink(temp_db_file)
    
    def test_threshold_filtering(self):
        """Test that threshold properly filters results."""
        
        # This is a simplified test focusing on the threshold logic
        test_caption_db = {
            "high_sim.jpg": {"caption": "geological cross-section", "path": "high_sim.jpg"},
            "low_sim.jpg": {"caption": "random photo", "path": "low_sim.jpg"}
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(test_caption_db, f)
            temp_db_file = f.name
        
        try:
            with patch('ms5_ragss.data_processing.extract_images_from_prompt.SentenceTransformer') as mock_sentence_class, \
                 patch('ms5_ragss.data_processing.extract_images_from_prompt.cosine_similarity') as mock_cosine:
                
                mock_sentence_model = Mock()
                mock_sentence_class.return_value = mock_sentence_model
                mock_sentence_model.encode.return_value = [[0.1, 0.2], [0.3, 0.4]]
                
                # Mock high similarity for first image, low for second
                mock_cosine.side_effect = [[[0.9]], [[0.1]]]  # Above and below threshold
                
                result = load_and_analyze_caption_db(
                    temp_db_file,
                    ["geological formation"],
                    threshold=0.5
                )
                
                # Only the high similarity image should be returned
                assert len(result) == 1
                assert "high_sim.jpg" in result
                assert "low_sim.jpg" not in result
        
        finally:
            os.unlink(temp_db_file)

