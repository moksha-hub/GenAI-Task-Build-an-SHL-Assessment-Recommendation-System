# SHL Product Catalogue Scraper
# This script scrapes assessment data from the SHL website
# Run this to collect and structure the data for the recommendation engine

import requests
from bs4 import BeautifulSoup
import json
import time
import re

class SHLCatalogueScraper:
    """
    Scrapes SHL product catalogue to build assessment database.
    
    Pipeline:
    1. Fetch catalogue pages from SHL website
    2. Parse HTML to extract assessment details
    3. Structure data into JSON format
    4. Save for use by recommendation engine
    """
    
    BASE_URL = "https://www.shl.com"
    CATALOGUE_URL = "https://www.shl.com/products/product-catalog/"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.assessments = []
    
    def fetch_page(self, url: str) -> BeautifulSoup:
        """Fetch and parse a single page."""
        print(f"Fetching: {url}")
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        return BeautifulSoup(response.text, 'html.parser')
    
    def scrape_catalogue_list(self) -> list:
        """Scrape the main catalogue page for assessment links."""
        soup = self.fetch_page(self.CATALOGUE_URL)
        
        # Find all assessment links in the catalogue
        assessment_links = []
        
        # Look for product cards/links
        for link in soup.find_all('a', href=True):
            href = link['href']
            if '/product-catalog/view/' in href:
                full_url = href if href.startswith('http') else self.BASE_URL + href
                if full_url not in assessment_links:
                    assessment_links.append(full_url)
        
        print(f"Found {len(assessment_links)} assessment links")
        return assessment_links
    
    def parse_assessment_page(self, url: str) -> dict:
        """Parse a single assessment page for details."""
        try:
            soup = self.fetch_page(url)
            
            # Extract assessment name
            name = ""
            title_elem = soup.find('h1') or soup.find('title')
            if title_elem:
                name = title_elem.get_text(strip=True)
                name = name.replace(' | SHL', '').replace(' - SHL', '').strip()
            
            # Extract description/content
            description = ""
            desc_elem = soup.find('meta', {'name': 'description'})
            if desc_elem:
                description = desc_elem.get('content', '')
            
            # Detect category from URL or content
            category = self._detect_category(url, soup)
            
            # Detect job levels
            job_levels = self._detect_job_levels(soup)
            
            # Detect focus areas
            focus_areas = self._detect_focus_areas(soup, name)
            
            # Detect test types
            test_types = self._detect_test_types(soup, name)
            
            # Detect duration
            duration = self._detect_duration(soup)
            
            return {
                "name": name,
                "url": url,
                "category": category,
                "job_levels": job_levels,
                "focus_areas": focus_areas,
                "test_type": test_types,
                "duration_minutes": duration,
                "remote_testing": True,  # Most SHL assessments support remote
                "adaptive": "adaptive" in name.lower() or "8.0" in name
            }
            
        except Exception as e:
            print(f"Error parsing {url}: {e}")
            return None
    
    def _detect_category(self, url: str, soup: BeautifulSoup) -> str:
        """Detect assessment category."""
        url_lower = url.lower()
        text = soup.get_text().lower()
        
        if 'verify' in url_lower or 'cognitive' in text:
            return "Cognitive"
        elif 'opq' in url_lower or 'personality' in text or 'mq' in url_lower:
            return "Personality"
        elif 'simulation' in url_lower or 'skills' in text:
            return "Skills"
        else:
            return "Job Focused"
    
    def _detect_job_levels(self, soup: BeautifulSoup) -> list:
        """Detect target job levels."""
        text = soup.get_text().lower()
        levels = []
        
        level_keywords = {
            "Entry Level": ["entry", "junior", "graduate", "intern"],
            "Professional": ["professional", "individual contributor"],
            "Manager": ["manager", "management", "leadership"],
            "Executive": ["executive", "senior manager", "director"],
            "Supervisor": ["supervisor", "team lead"]
        }
        
        for level, keywords in level_keywords.items():
            if any(kw in text for kw in keywords):
                levels.append(level)
        
        return levels if levels else ["Professional"]
    
    def _detect_focus_areas(self, soup: BeautifulSoup, name: str) -> list:
        """Detect assessment focus areas."""
        text = (soup.get_text() + " " + name).lower()
        areas = []
        
        focus_keywords = {
            "Leadership": ["leadership", "leader"],
            "Problem Solving": ["problem solving", "analytical"],
            "Communication": ["communication", "verbal"],
            "Customer Service": ["customer service", "customer relations"],
            "Sales": ["sales", "selling"],
            "Technical Skills": ["technical", "coding", "programming"],
            "Numerical": ["numerical", "math", "calculation"],
            "Administration": ["admin", "administrative", "organization"]
        }
        
        for area, keywords in focus_keywords.items():
            if any(kw in text for kw in keywords):
                areas.append(area)
        
        return areas if areas else ["General Aptitude"]
    
    def _detect_test_types(self, soup: BeautifulSoup, name: str) -> list:
        """Detect test types."""
        text = (soup.get_text() + " " + name).lower()
        types = []
        
        if any(w in text for w in ["cognitive", "reasoning", "verify"]):
            types.append("Cognitive")
        if any(w in text for w in ["behavioral", "behaviour", "situational"]):
            types.append("Behavioral")
        if any(w in text for w in ["personality", "opq", "mq"]):
            types.append("Personality")
        if any(w in text for w in ["skills", "simulation", "typing"]):
            types.append("Skills")
        
        return types if types else ["Behavioral"]
    
    def _detect_duration(self, soup: BeautifulSoup) -> int:
        """Detect test duration in minutes."""
        text = soup.get_text()
        
        # Look for duration patterns
        patterns = [
            r'(\d+)\s*minutes',
            r'(\d+)\s*mins',
            r'duration[:\s]+(\d+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return int(match.group(1))
        
        return None
    
    def scrape_all(self) -> list:
        """Run the full scraping pipeline."""
        print("=" * 50)
        print("SHL Product Catalogue Scraper")
        print("=" * 50)
        
        # Step 1: Get all assessment links
        links = self.scrape_catalogue_list()
        
        # Step 2: Parse each assessment page
        for i, url in enumerate(links):
            print(f"\n[{i+1}/{len(links)}] Processing...")
            assessment = self.parse_assessment_page(url)
            
            if assessment and assessment['name']:
                self.assessments.append(assessment)
                print(f"  [OK] {assessment['name']}")
            
            # Be nice to the server
            time.sleep(1)
        
        print(f"\n{'=' * 50}")
        print(f"Scraped {len(self.assessments)} assessments")
        return self.assessments
    
    def save_to_json(self, filepath: str = "data/shl_assessments.json"):
        """Save scraped data to JSON file."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.assessments, f, indent=2, ensure_ascii=False)
        
        print(f"Saved to {filepath}")


# Main execution
if __name__ == "__main__":
    scraper = SHLCatalogueScraper()
    
    # Run the scraping pipeline
    assessments = scraper.scrape_all()
    
    # Save results
    scraper.save_to_json("data/shl_assessments.json")
    
    print("\n✅ Scraping complete!")
    print(f"Total assessments: {len(assessments)}")
