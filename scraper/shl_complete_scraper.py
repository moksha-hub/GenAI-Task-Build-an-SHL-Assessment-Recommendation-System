
import requests
from bs4 import BeautifulSoup
import json
import time
import os

def scrape_shl_assessments(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        assessments = []
        
        # Select product cards
        cards = soup.select('.search-result-item')
        
        if not cards:
            # Fallback selector just in case structure varies
            cards = soup.select('.card')
            
        for card in cards:
            title_elem = card.select_one('.search-result-item__title')
            link_elem = card.select_one('a')
            
            if title_elem and link_elem:
                name = title_elem.text.strip()
                href = link_elem.get('href')
                if not href.startswith('http'):
                    href = 'https://www.shl.com' + href
                
                # Extract meta-data
                # Assuming structure: .search-result-item__meta contains tags
                meta_tags = [m.text.strip() for m in card.select('.search-result-item__category')]
                
                # Extract description if available
                desc = ""
                desc_elem = card.select_one('.search-result-item__content')
                if desc_elem:
                    desc = desc_elem.text.strip()
                    
                assessments.append({
                    "name": name,
                    "url": href,
                    "category": meta_tags[0] if meta_tags else "General",
                    "description": desc,
                    "job_levels": [],  # Would need deep scraping
                    "focus_areas": [t for t in meta_tags if t], 
                    "test_type": meta_tags  # Using tags as proxy for test type
                })
                
        return assessments
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return []

def main():
    print("Starting Comprehensive SHL Scraper (All Types)...")
    
    # Types: 1=Individual Test, 2=Solution Package, 3=Service, 4=Tech Solution
    product_types = [1, 2, 3, 4] 
    
    all_assessments = []
    
    for p_type in product_types:
        print(f"\n--- Scraping Product Type {p_type} ---")
        base_url = f"https://www.shl.com/solutions/products/product-catalog/?type={p_type}"
        page = 1
        
        while True:
            if page == 1:
                url = base_url
            else:
                url = f"{base_url}&pg={page}"
                
            print(f"Scraping {url}...")
            assessments = scrape_shl_assessments(url)
            
            if not assessments:
                print(f"No more assessments found for Type {p_type}. Moving next.")
                break
            
            new_count = 0
            for a in assessments:
                # Deduplicate by URL
                if not any(exist['url'] == a['url'] for exist in all_assessments):
                    all_assessments.append(a)
                    new_count += 1
            
            print(f"Page {page}: Found {len(assessments)} raw, {new_count} new unique. Total: {len(all_assessments)}")
            
            if len(assessments) == 0:
                 break
                 
            page += 1
            time.sleep(1) # Be polite

    # Save Data
    os.makedirs('data', exist_ok=True)
    with open('data/shl_assessments.json', 'w', encoding='utf-8') as f:
        json.dump(all_assessments, f, indent=2)
        
    print(f"\n✅ Scraping Complete. Saved {len(all_assessments)} assessments to data/shl_assessments.json")

if __name__ == "__main__":
    main()
