
import requests
from bs4 import BeautifulSoup
import json
import time
import pandas as pd
import os

# 1. Config
COOKIES = "CookieConsent={stamp:%27XpJ2gpB1fnQOiGY95y0rspVPAsD9uJbw++D/150EcM7EVG2MZJaE8w==%27%2Cnecessary:true%2Cpreferences:true%2Cstatistics:true%2Cmarketing:true%2Cmethod:%27explicit%27%2Cver:3%2Cutc:1765862179610%2Cregion:%27in%27}; GA4_ga=GA1.1.1898520334.1765862097; _vwo_uuid_v2=DE5871EB241310484D8EA00DB35C0663E|5acc4ab3508c71415ab79a89055b12df; _vwo_uuid=DE5871EB241310484D8EA00DB35C0663E; _gcl_au=1.1.618009817.1765863492; _clck=1fbno7c%5E2%5Eg1x%5E0%5E2176; journey_start=https://www.shl.com/products/product-catalog/?type=1; _clsk=1t8pkpk%5E1765982296224%5E1%5E1%5Ej.clarity.ms%2Fcollect; GA4_ga_N151V2PPE2=GS2.1.s1765982296$o3$g0$t1765982295$j59$l0$h0; _vwo_sn=120116%3A1; _vwo_ds=3%241765862181%3A24.72023137%3A%3A%3A%3A%3A1765982297%3A1765959302%3A3; _vis_opt_s=3%7C; _vis_opt_test_cookie=1"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"

HEADERS = {
    'User-Agent': UA,
    'Cookie': COOKIES,
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Referer': 'https://www.shl.com/'
}

def get_soup(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            return BeautifulSoup(r.text, 'html.parser')
        print(f"  [!] Status {r.status_code} for {url}")
    except Exception as e:
        print(f"  [!] Error: {e}")
    return None

def scrape_catalog_type1():
    print("\n--- Scraping Catalog Type 1 ---")
    assessments = []
    base_url = "https://www.shl.com/solutions/products/product-catalog/?type=1"
    page = 1
    
    while True:
        url = f"{base_url}&pg={page}" if page > 1 else base_url
        print(f"Fetching Page {page}...")
        soup = get_soup(url)
        
        if not soup: break
        
        items = soup.select('.search-result-item')
        if not items: items = soup.select('article.card')
        
        if not items:
            print("  No items found. Done.")
            break
            
        print(f"  Found {len(items)} items.")
        
        for item in items:
            title_node = item.select_one('.search-result-item__title') or item.select_one('h3')
            link_node = item.select_one('a')
            if title_node:
                name = title_node.get_text(strip=True)
                href = link_node['href'] if link_node else ""
                if href and not href.startswith('http'): href = "https://www.shl.com" + href
                
                cat = item.select_one('.search-result-item__category')
                category = cat.get_text(strip=True) if cat else "General"
                
                assessments.append({
                    "name": name, 
                    "url": href.lower(),
                    "category": category,
                    "description": name,
                    "job_levels": [],
                    "focus_areas": [category],
                    "test_type": [category]
                })
        
        page += 1
        time.sleep(1)
        
    return assessments

def scrape_specific_urls(url_list):
    print(f"\n--- Scraping {len(url_list)} Specific Missing URLs ---")
    assessments = []
    
    for i, url in enumerate(url_list):
        print(f"[{i+1}/{len(url_list)}] {url}")
        soup = get_soup(url)
        if soup:
            # Parse detail page
            title_node = soup.select_one('h1') or soup.find('title')
            name = title_node.get_text(strip=True).replace(' | SHL', '') if title_node else "Unknown"
            
            # Try to get meta description
            desc_meta = soup.find('meta', {'name': 'description'})
            desc = desc_meta['content'] if desc_meta else name
            
            assessments.append({
                "name": name,
                "url": url.lower(),
                "category": "Solution",
                "description": desc,
                "job_levels": [],
                "focus_areas": ["Solution"],
                "test_type": ["Solution"]
            })
            time.sleep(1)
        else:
            print("  Failed to load.")
            
    return assessments

def main():
    # 1. Get List of Missing URLs from Dataset
    print("Extracting targets from dataset...")
    df = pd.read_excel('Gen_AI Dataset.xlsx', sheet_name='Train-Set')
    truth_urls = [str(row.iloc[1]).strip().lower() for _, row in df.iterrows() if pd.notna(row.iloc[1])]
    
    # Identify 'Solution' URLs (containing /solution/)
    solution_urls = sorted(list(set([u for u in truth_urls if '/solutions/' in u and '/product-catalog/' not in u])))
    # Note: Some might include product-catalog but check carefully. The pattern was /solutions/slug/
    # Let's just take anything with /solutions/ that is NOT collected by Type 1 scraper later if we want.
    # But for now, explicitly scrape the "Solutions" identified earlier.
    # Actually, simpler: scrape ALL unique Truth URLs that we don't find in catalog.
    
    # 2. Scrape Catalog
    catalog_data = scrape_catalog_type1()
    collected_urls = {a['url'] for a in catalog_data}
    
    # 3. Identify Missing
    missing_urls = [u for u in truth_urls if u not in collected_urls]
    unique_missing = sorted(list(set(missing_urls)))
    
    if unique_missing:
        print(f"Found {len(unique_missing)} URLs in Ground Truth missing from Type 1 catalog.")
        missing_data = scrape_specific_urls(unique_missing)
        catalog_data.extend(missing_data)
        
    # 4. Save
    print(f"\nTotal Assessments: {len(catalog_data)}")
    with open('data/shl_assessments.json', 'w', encoding='utf-8') as f:
        json.dump(catalog_data, f, indent=2)
    print("Saved to data/shl_assessments.json")

if __name__ == "__main__":
    main()
