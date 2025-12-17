"""
SHL Product Catalogue - Enhanced Scraper with Pagination
Scrapes ALL Individual Test Solutions (377+ target) from SHL website.

The SHL catalogue uses pagination - we need to handle:
1. Multiple pages of results
2. Different categories/filters
3. Extract all assessment details

USAGE: python scraper/shl_enhanced_scraper.py
OUTPUT: data/shl_all_assessments.json
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
from urllib.parse import urljoin, urlparse, parse_qs
from typing import List, Dict, Set
import os

class SHLEnhancedScraper:
    """
    Enhanced scraper to collect 377+ Individual Test Solutions from SHL.
    
    Strategy:
    1. Scrape the main product catalog with pagination
    2. Follow all assessment detail links
    3. Extract comprehensive metadata
    4. Deduplicate and save
    """
    
    BASE_URL = "https://www.shl.com"
    
    # Multiple entry points to ensure comprehensive coverage
    CATALOG_URLS = [
        "https://www.shl.com/solutions/products/product-catalog/",
        "https://www.shl.com/products/product-catalog/",
    ]
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        })
        self.assessments = {}  # Use dict for deduplication by URL
        self.visited_urls = set()
        
    def fetch_page(self, url: str, retries: int = 3) -> BeautifulSoup:
        """Fetch and parse a page with retry logic."""
        for attempt in range(retries):
            try:
                print(f"  Fetching: {url}")
                response = self.session.get(url, timeout=30)
                response.raise_for_status()
                return BeautifulSoup(response.text, 'html.parser')
            except Exception as e:
                print(f"  ⚠ Attempt {attempt + 1} failed: {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
        return None
    
    def extract_assessment_links(self, soup: BeautifulSoup, base_url: str) -> Set[str]:
        """Extract all assessment detail page links from a catalog page."""
        links = set()
        
        # Common patterns for assessment links
        patterns = [
            '/product-catalog/view/',
            '/products/assessments/',
            '/solutions/products/assessments/',
        ]
        
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # Check if it's an assessment link
            if any(pattern in href for pattern in patterns):
                full_url = urljoin(base_url, href)
                # Normalize URL
                full_url = full_url.split('?')[0].rstrip('/')
                links.add(full_url)
        
        return links
    
    def find_pagination_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Find pagination links on the catalog page."""
        pagination_links = []
        
        # Look for pagination elements
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            # Check for page parameters
            if 'page=' in href or 'start=' in href or '/page/' in href:
                full_url = urljoin(base_url, href)
                if full_url not in self.visited_urls:
                    pagination_links.append(full_url)
        
        # Also look for numbered pagination
        nav = soup.find('nav', class_=re.compile(r'pagination|pager', re.I))
        if nav:
            for a_tag in nav.find_all('a', href=True):
                full_url = urljoin(base_url, a_tag['href'])
                if full_url not in self.visited_urls:
                    pagination_links.append(full_url)
        
        return pagination_links
    
    def parse_assessment_detail(self, url: str) -> Dict:
        """Parse a single assessment detail page."""
        if url in self.visited_urls:
            return None
            
        self.visited_urls.add(url)
        soup = self.fetch_page(url)
        
        if not soup:
            return None
        
        assessment = {
            "url": url,
            "name": "",
            "category": "",
            "job_levels": [],
            "focus_areas": [],
            "test_type": [],
            "duration_minutes": None,
            "remote_testing": True,
            "adaptive": False,
            "description": ""
        }
        
        # Extract name
        h1 = soup.find('h1')
        if h1:
            assessment["name"] = h1.get_text(strip=True)
            # Clean up name
            assessment["name"] = assessment["name"].replace(' | SHL', '').replace(' - SHL', '').strip()
        
        # Extract meta description
        meta = soup.find('meta', {'name': 'description'})
        if meta:
            assessment["description"] = meta.get('content', '')
        
        # Get full page text for analysis
        page_text = soup.get_text().lower()
        
        # Detect category
        assessment["category"] = self._detect_category(url, page_text)
        
        # Detect job levels
        assessment["job_levels"] = self._detect_job_levels(page_text)
        
        # Detect focus areas
        assessment["focus_areas"] = self._detect_focus_areas(page_text, assessment["name"])
        
        # Detect test types
        assessment["test_type"] = self._detect_test_types(page_text, assessment["name"])
        
        # Detect duration
        assessment["duration_minutes"] = self._detect_duration(page_text)
        
        # Detect adaptive
        assessment["adaptive"] = 'adaptive' in page_text or '8.0' in assessment["name"]
        
        return assessment
    
    def _detect_category(self, url: str, text: str) -> str:
        """Detect assessment category."""
        url_lower = url.lower()
        
        if 'verify' in url_lower or 'cognitive' in text:
            return "Cognitive Assessments"
        elif 'opq' in url_lower or 'personality' in text:
            return "Personality Assessments"
        elif 'simulation' in url_lower or 'skills' in text:
            return "Skills and Simulations"
        elif 'situational' in text:
            return "Behavioral Assessments"
        else:
            return "Job Focused Assessments"
    
    def _detect_job_levels(self, text: str) -> List[str]:
        """Detect target job levels."""
        levels = []
        
        level_map = {
            "Entry Level": ["entry level", "entry-level", "junior", "graduate", "intern", "fresher"],
            "Professional": ["professional", "mid-level", "individual contributor", "specialist"],
            "Manager": ["manager", "management", "leadership", "supervisor"],
            "Senior Manager": ["senior manager", "director", "vp", "vice president"],
            "Executive": ["executive", "c-suite", "ceo", "cfo", "cto", "chief"],
        }
        
        for level, keywords in level_map.items():
            if any(kw in text for kw in keywords):
                levels.append(level)
        
        return levels if levels else ["Professional"]
    
    def _detect_focus_areas(self, text: str, name: str) -> List[str]:
        """Detect assessment focus areas."""
        combined = (text + " " + name.lower())
        areas = []
        
        focus_map = {
            "Leadership": ["leadership", "leading", "leader"],
            "Problem Solving": ["problem solving", "critical thinking", "analytical"],
            "Communication": ["communication", "verbal", "written"],
            "Customer Service": ["customer service", "customer support", "client"],
            "Sales": ["sales", "selling", "account management"],
            "Technical Skills": ["technical", "coding", "programming", "developer", "software"],
            "Numerical": ["numerical", "mathematical", "calculation", "math"],
            "Reasoning": ["reasoning", "logical", "deductive", "inductive"],
            "Administration": ["administrative", "admin", "clerical", "office"],
            "Healthcare": ["healthcare", "medical", "nursing", "patient"],
            "Banking": ["banking", "finance", "financial", "teller"],
            "Hospitality": ["hospitality", "hotel", "restaurant", "guest"],
            "Retail": ["retail", "store", "selling"],
        }
        
        for area, keywords in focus_map.items():
            if any(kw in combined for kw in keywords):
                areas.append(area)
        
        return areas[:5] if areas else ["General Aptitude"]
    
    def _detect_test_types(self, text: str, name: str) -> List[str]:
        """Detect test types."""
        combined = (text + " " + name.lower())
        types = []
        
        type_map = {
            "Cognitive": ["cognitive", "reasoning", "verify", "aptitude", "ability"],
            "Behavioral": ["behavioral", "behaviour", "situational", "judgment"],
            "Personality": ["personality", "opq", "mq", "motivational"],
            "Skills": ["skills", "simulation", "typing", "microsoft", "coding"],
            "Technical": ["technical", "programming", "coding", "developer"],
        }
        
        for test_type, keywords in type_map.items():
            if any(kw in combined for kw in keywords):
                types.append(test_type)
        
        return types if types else ["Behavioral"]
    
    def _detect_duration(self, text: str) -> int:
        """Detect test duration in minutes."""
        patterns = [
            r'(\d+)\s*(?:minutes|mins|min)',
            r'duration[:\s]+(\d+)',
            r'(\d+)\s*minute',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                duration = int(match.group(1))
                if 5 <= duration <= 240:  # Reasonable duration range
                    return duration
        
        return None
    
    def scrape_catalog_page(self, url: str) -> Set[str]:
        """Scrape a single catalog page for assessment links."""
        if url in self.visited_urls:
            return set()
            
        self.visited_urls.add(url)
        soup = self.fetch_page(url)
        
        if not soup:
            return set()
        
        # Extract assessment links
        links = self.extract_assessment_links(soup, url)
        
        # Find and queue pagination links
        pagination = self.find_pagination_links(soup, url)
        for page_url in pagination:
            if page_url not in self.visited_urls:
                new_links = self.scrape_catalog_page(page_url)
                links.update(new_links)
        
        return links
    
    def scrape_all(self) -> List[Dict]:
        """Run the full scraping pipeline."""
        print("=" * 60)
        print("SHL Enhanced Scraper - Target: 377+ Assessments")
        print("=" * 60)
        
        all_assessment_urls = set()
        
        # Step 1: Scrape catalog pages
        print("\n📋 Step 1: Scraping catalog pages...")
        for catalog_url in self.CATALOG_URLS:
            print(f"\n  Starting from: {catalog_url}")
            links = self.scrape_catalog_page(catalog_url)
            all_assessment_urls.update(links)
            print(f"  Found {len(links)} assessment links")
        
        print(f"\n📊 Total unique assessment URLs found: {len(all_assessment_urls)}")
        
        # Step 2: Parse each assessment detail page
        print("\n📝 Step 2: Parsing assessment details...")
        for i, url in enumerate(all_assessment_urls, 1):
            try:
                print(f"\n[{i}/{len(all_assessment_urls)}]")
                assessment = self.parse_assessment_detail(url)
                
                if assessment and assessment.get('name'):
                    self.assessments[url] = assessment
                    print(f"  ✓ {assessment['name'][:60]}")
                
                # Rate limiting
                time.sleep(0.5)
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
        
        print(f"\n{'=' * 60}")
        print(f"✅ Scraped {len(self.assessments)} assessments")
        
        return list(self.assessments.values())
    
    def save_to_json(self, filepath: str = "data/shl_all_assessments.json"):
        """Save scraped data to JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        assessments_list = list(self.assessments.values())
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(assessments_list, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved {len(assessments_list)} assessments to {filepath}")
        
        # Print category breakdown
        categories = {}
        for a in assessments_list:
            cat = a.get('category', 'Unknown')
            categories[cat] = categories.get(cat, 0) + 1
        
        print("\n📊 Category breakdown:")
        for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
            print(f"   {cat}: {count}")


if __name__ == "__main__":
    scraper = SHLEnhancedScraper()
    
    # Run the scraping pipeline
    assessments = scraper.scrape_all()
    
    # Save results
    scraper.save_to_json("data/shl_all_assessments.json")
    
    print("\n✅ Scraping complete!")
    print(f"Total assessments: {len(assessments)}")
    
    if len(assessments) < 377:
        print(f"\n⚠ Note: Found {len(assessments)} assessments, which is less than the 377 target.")
        print("   The SHL website structure may have changed, or some assessments")
        print("   may require authentication/different access methods.")
