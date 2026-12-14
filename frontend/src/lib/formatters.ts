/**
 * Shared Formatting Utilities for CascadeETA Workspace.
 * Engineered by Manish Kumar Desireddi.
 * 
 * - formatDelayHours: Enforces a ±0.05h deadband, non-oxymoronic early/delayed labels, and semantic color classes.
 * - formatShipmentId: Shortens long trip identifier strings (e.g. TRIP-8606…6522).
 * - formatNodeName: Maps Indian postal prefix codes (198 distinct 3-digit prefixes + 2-digit fallbacks) to authentic freight sortation hubs.
 * - formatCorridorName: Renders origin-to-destination corridor labels with deduplication.
 * - formatFeatureName: Maps raw model feature keys to operational titles.
 */

export interface FormattedDelay {
  formatted: string;
  statusText: string;
  statusLabel: string;
  isAhead: boolean;
  isOntime: boolean;
  isLate: boolean;
  colorClass: string;
}

/**
 * Formats a delay value in hours with an authoritative ±0.05h deadband.
 * `formatted` always returns a pure signed hour string ("-0.4h", "0.0h", "+1.2h") for additive TreeSHAP bars and simulator deltas.
 * `statusText` returns human schedule status ("0.4h Early", "On Schedule", "+1.2h Delay") for shipment arrival status badges.
 */
export function formatDelayHours(hours: number | null | undefined): FormattedDelay {
  if (hours === null || hours === undefined || isNaN(hours)) {
    return {
      formatted: "0.0h",
      statusText: "On Schedule",
      statusLabel: "On Schedule",
      isAhead: false,
      isOntime: true,
      isLate: false,
      colorClass: "text-[var(--text-muted)] font-mono",
    };
  }

  // Deadband threshold: ±0.05h (~3 minutes)
  if (Math.abs(hours) < 0.05) {
    return {
      formatted: "0.0h",
      statusText: "On Schedule",
      statusLabel: "On Schedule",
      isAhead: false,
      isOntime: true,
      isLate: false,
      colorClass: "text-[var(--text-muted)] font-mono",
    };
  }

  if (hours >= 0.05) {
    const formattedHours = hours.toFixed(1);
    return {
      formatted: `+${formattedHours}h`,
      statusText: `+${formattedHours}h Delay`,
      statusLabel: "Delayed",
      isAhead: false,
      isOntime: false,
      isLate: true,
      colorClass: "text-[var(--risk-critical)] font-mono font-medium",
    };
  }

  // hours <= -0.05 (ahead of schedule / negative delay)
  const absHours = Math.abs(hours).toFixed(1);
  return {
    formatted: `-${absHours}h`,
    statusText: `${absHours}h Early`,
    statusLabel: "Ahead of Schedule",
    isAhead: true,
    isOntime: false,
    isLate: false,
    colorClass: "text-[var(--risk-low)] font-mono font-medium",
  };
}

/**
 * Renders shipment arrival schedule status string ("0.4h Early", "On Schedule", "+1.2h Delay").
 */
export function formatScheduleStatus(hours: number | null | undefined): string {
  if (hours === null || hours === undefined || isNaN(hours) || Math.abs(hours) < 0.05) {
    return "On Schedule";
  }
  if (hours <= -0.05) {
    return `${Math.abs(hours).toFixed(1)}h Early`;
  }
  return `+${hours.toFixed(1)}h Delay`;
}

/**
 * Formats long shipment trip IDs into human-readable, recognizable tokens.
 * e.g., "trip_153671703263480019" -> "TRIP-1536…0019"
 */
export function formatShipmentId(id: string | null | undefined): string {
  if (!id) return "TRIP-UNKNOWN";

  const cleanId = id.replace(/^(trip[-_]?)/i, "");
  if (cleanId.length <= 8) {
    return `TRIP-${cleanId}`;
  }
  // The leading digits are a shared timestamp prefix; only the tail discriminates trips.
  return `TRIP-…${cleanId.slice(-6)}`;
}

/** Short carrier label: "DELHIVERY_FTL" -> "FTL". */
export function formatCarrier(carrierId: string | null | undefined): string {
  if (!carrierId) return "Unknown";
  return carrierId.replace(/^DELHIVERY_/i, "").replace(/_/g, " ");
}

/**
 * Comprehensive Indian Postal Code & Hub Zone Mapping.
 * Maps all 198 verified 3-digit PIN prefixes present in the dataset,
 * plus 2-digit regional fallback directories (IND11 - IND85).
 */
const PIN_ZONE_DIRECTORY: Record<string, { city: string; facility: string }> = {
  // 198 Distinct 3-Digit Indian Sorting Districts
  IND110: { city: "Delhi", facility: "Central Air & Rail Gateway" },
  IND123: { city: "Rewari", facility: "Haryana Feeder Terminal" },
  IND131: { city: "Sonipat", facility: "NCR North Consolidation" },
  IND133: { city: "Ambala", facility: "Grand Trunk Linehaul Hub" },
  IND135: { city: "Yamunanagar", facility: "Shivalik Transit Depot" },
  IND145: { city: "Pathankot", facility: "Punjab North Crossdock" },
  IND160: { city: "Chandigarh", facility: "Tri-City Consolidation Center" },
  IND173: { city: "Solan", facility: "Himachal Industrial Gateway" },
  IND174: { city: "Bilaspur", facility: "Himachal Feeder Depot" },
  IND175: { city: "Mandi", facility: "Central Himachal Sort Facility" },
  IND176: { city: "Kangra", facility: "Dharamshala Transit Depot" },
  IND177: { city: "Hamirpur", facility: "Hill District Crossdock" },
  IND201: { city: "Ghaziabad", facility: "NCR East Logistics Park" },
  IND202: { city: "Aligarh", facility: "Braj Linehaul Terminal" },
  IND203: { city: "Bulandshahr", facility: "Western UP Sort Depot" },
  IND204: { city: "Hathras", facility: "Feeder Depot" },
  IND205: { city: "Mainpuri", facility: "Transit Facility" },
  IND206: { city: "Etawah", facility: "Yamuna Expressway Crossdock" },
  IND207: { city: "Etah", facility: "Central UP Depot" },
  IND209: { city: "Kanpur Dehat", facility: "Industrial Freight Terminal" },
  IND210: { city: "Banda", facility: "Bundelkhand Sort Depot" },
  IND211: { city: "Prayagraj", facility: "Sangam Linehaul Hub" },
  IND212: { city: "Kaushambi", facility: "Transit Terminal" },
  IND233: { city: "Ghazipur", facility: "Eastern UP Crossdock" },
  IND243: { city: "Bareilly", facility: "Rohilkhand Linehaul Terminal" },
  IND244: { city: "Moradabad", facility: "Brass Corridor Sort Center" },
  IND246: { city: "Kotdwar", facility: "Garhwal Shivalik Depot" },
  IND250: { city: "Meerut", facility: "Western UP Mega Terminal" },
  IND251: { city: "Muzaffarnagar", facility: "Sugar Belt Linehaul Hub" },
  IND261: { city: "Sitapur", facility: "Awadh Feeder Center" },
  IND262: { city: "Pilibhit", facility: "Tarai Transit Facility" },
  IND263: { city: "Haldwani", facility: "Kumaon Gateway Terminal" },
  IND275: { city: "Mau", facility: "Eastern Linehaul Depot" },
  IND276: { city: "Azamgarh", facility: "Purvanchal Transit Hub" },
  IND283: { city: "Firozabad", facility: "Taj Corridor Sort Depot" },
  IND284: { city: "Jhansi", facility: "Bundelkhand Linehaul Junction" },
  IND285: { city: "Orai", facility: "Jalaun Transit Depot" },
  IND301: { city: "Alwar", facility: "Matsya Industrial Logistics Park" },
  IND302: { city: "Jaipur", facility: "Rajasthan Central Gateway" },
  IND303: { city: "Dausa", facility: "Jaipur Rural Sort Depot" },
  IND305: { city: "Ajmer", facility: "Central Rajasthan Crossdock" },
  IND306: { city: "Pali", facility: "Marwar Feeder Terminal" },
  IND313: { city: "Udaipur", facility: "Mewar Linehaul Terminal" },
  IND322: { city: "Sawai Madhopur", facility: "Ranthambore Transit Depot" },
  IND328: { city: "Dholpur", facility: "Chambal Border Facility" },
  IND331: { city: "Churu", facility: "Shekhawati Transit Depot" },
  IND332: { city: "Sikar", facility: "Khatu Sort Terminal" },
  IND333: { city: "Jhunjhunu", facility: "Copper Belt Crossdock" },
  IND334: { city: "Bikaner", facility: "Thar Linehaul Terminal" },
  IND341: { city: "Nagaur", facility: "Mid-Rajasthan Transit Hub" },
  IND342: { city: "Jodhpur", facility: "Marwar Logistics Hub" },
  IND344: { city: "Barmer", facility: "Thar Energy Corridor Depot" },
  IND345: { city: "Jaisalmer", facility: "Desert Gateway Crossdock" },
  IND360: { city: "Rajkot", facility: "Saurashtra Central Hub" },
  IND362: { city: "Junagadh", facility: "Gir Transit Facility" },
  IND363: { city: "Surendranagar", facility: "Gateway Crossdock" },
  IND364: { city: "Bhavnagar", facility: "Saurashtra Coastal Depot" },
  IND370: { city: "Gandhidham", facility: "Kandla Mundra Port Hub" },
  IND382: { city: "Gandhinagar", facility: "Capital & Sanand Auto Hub" },
  IND383: { city: "Himatnagar", facility: "North Gujarat Feeder" },
  IND384: { city: "Mehsana", facility: "North Gujarat Linehaul Depot" },
  IND385: { city: "Palanpur", facility: "Banaskantha Transit Hub" },
  IND388: { city: "Anand", facility: "Charotar Dairy Corridor Depot" },
  IND389: { city: "Godhra", facility: "Panchmahal Sort Facility" },
  IND390: { city: "Vadodara", facility: "Central Gujarat Logistics Center" },
  IND395: { city: "Surat", facility: "Diamond & Textile Linehaul Hub" },
  IND403: { city: "Goa", facility: "Mormugao Coastal Gateway" },
  IND411: { city: "Pune", facility: "Deccan Linehaul Fulfillment Park" },
  IND412: { city: "Baramati", facility: "Pune Rural Feeder Hub" },
  IND413: { city: "Solapur", facility: "Siddheshwar Crossdock" },
  IND414: { city: "Ahmednagar", facility: "Central Maharashtra Depot" },
  IND415: { city: "Satara", facility: "Western Ghats Linehaul Facility" },
  IND416: { city: "Kolhapur", facility: "South Maharashtra Terminal" },
  IND421: { city: "Bhiwandi", facility: "MMR North Mega Logistics Hub" },
  IND422: { city: "Nashik", facility: "Khandesh Gateway Terminal" },
  IND423: { city: "Malegaon", facility: "North Maharashtra Transit Depot" },
  IND424: { city: "Dhule", facility: "NH52 Junction Sort Center" },
  IND425: { city: "Jalgaon", facility: "Khandesh Agro Freight Depot" },
  IND431: { city: "Chhatrapati Sambhajinagar", facility: "Marathwada Hub" },
  IND450: { city: "Khandwa", facility: "Nimar Transit Facility" },
  IND452: { city: "Indore", facility: "Malwa Mega Sortation Center" },
  IND454: { city: "Pithampur", facility: "Indore Industrial Crossdock" },
  IND457: { city: "Ratlam", facility: "Western Railway Linehaul Hub" },
  IND460: { city: "Betul", facility: "Satpura Feeder Depot" },
  IND461: { city: "Itarsi", facility: "Central Railway Mega Crossdock" },
  IND462: { city: "Bhopal", facility: "Central MP Linehaul Terminal" },
  IND464: { city: "Vidisha", facility: "Betwa Transit Depot" },
  IND465: { city: "Shajapur", facility: "Malwa Feeder Facility" },
  IND470: { city: "Sagar", facility: "Bundelkhand Sort Facility" },
  IND473: { city: "Guna", facility: "Central Transit Depot" },
  IND474: { city: "Gwalior", facility: "Chambal Linehaul Hub" },
  IND475: { city: "Datia", facility: "Feeder Depot" },
  IND480: { city: "Chhindwara", facility: "Satpura South Crossdock" },
  IND481: { city: "Balaghat", facility: "Wainganga Transit Depot" },
  IND485: { city: "Satna", facility: "Vindhya Industrial Hub" },
  IND486: { city: "Rewa", facility: "Vindhya Linehaul Terminal" },
  IND487: { city: "Narsinghpur", facility: "Narmada Valley Depot" },
  IND501: { city: "Shamshabad", facility: "Hyderabad Air Cargo Gateway" },
  IND502: { city: "Medak", facility: "Sangareddy Industrial Hub" },
  IND503: { city: "Nizamabad", facility: "North Telangana Crossdock" },
  IND507: { city: "Khammam", facility: "Telangana East Feeder Depot" },
  IND508: { city: "Nalgonda", facility: "Transit Terminal" },
  IND509: { city: "Mahbubnagar", facility: "Palamuru Sort Facility" },
  IND515: { city: "Anantapur", facility: "Rayalaseema Auto Corridor Depot" },
  IND518: { city: "Kurnool", facility: "Tungabhadra Linehaul Hub" },
  IND521: { city: "Machilipatnam", facility: "Krishna Coastal Facility" },
  IND530: { city: "Visakhapatnam", facility: "Bay of Bengal Port Hub" },
  IND532: { city: "Srikakulam", facility: "North Coastal Transit Depot" },
  IND535: { city: "Vizianagaram", facility: "East Coast Linehaul Hub" },
  IND560: { city: "Bengaluru", facility: "South India Mega Fulfillment Park" },
  IND561: { city: "Doddaballapur", facility: "Bengaluru North Crossdock" },
  IND562: { city: "Hoskote", facility: "Bengaluru East Auto Freight Terminal" },
  IND563: { city: "Kolar", facility: "Gold Fields Logistics Depot" },
  IND570: { city: "Mysuru", facility: "Heritage City Linehaul Terminal" },
  IND571: { city: "Mandya", facility: "Sugar Corridor Transit Depot" },
  IND572: { city: "Tumakuru", facility: "Vasanthanarasapura Industrial Hub" },
  IND573: { city: "Hassan", facility: "Malnad Feeder Facility" },
  IND574: { city: "Puttur", facility: "Dakshina Kannada Crossdock" },
  IND575: { city: "Mangaluru", facility: "New Mangalore Port Terminal" },
  IND576: { city: "Udupi", facility: "Coastal Karnataka Transit Depot" },
  IND577: { city: "Davanagere", facility: "Central Karnataka Hub" },
  IND580: { city: "Hubballi", facility: "North Karnataka Junction Hub" },
  IND581: { city: "Karwar", facility: "Uttara Kannada Coastal Depot" },
  IND582: { city: "Gadag", facility: "Cotton Belt Feeder Depot" },
  IND583: { city: "Ballari", facility: "Steel City Linehaul Terminal" },
  IND584: { city: "Raichur", facility: "Doab Freight Facility" },
  IND585: { city: "Kalaburagi", facility: "Kalyana-Karnataka Hub" },
  IND586: { city: "Vijayapura", facility: "Adil Shahi Sort Center" },
  IND587: { city: "Bagalkote", facility: "Ghataprabha Crossdock" },
  IND591: { city: "Chikkodi", facility: "Belagavi North Transit Depot" },
  IND600: { city: "Chennai", facility: "Chennai Port & Air Linehaul Hub" },
  IND602: { city: "Tiruvallur", facility: "Industrial Corridor Crossdock" },
  IND606: { city: "Tiruvannamalai", facility: "Temple City Feeder Depot" },
  IND608: { city: "Cuddalore", facility: "Coastal Tamil Nadu Terminal" },
  IND609: { city: "Mayiladuthurai", facility: "Cauvery Delta Depot" },
  IND613: { city: "Thanjavur", facility: "Delta Linehaul Hub" },
  IND614: { city: "Tiruvarur", facility: "Agro Feeder Facility" },
  IND621: { city: "Ariyalur", facility: "Cement Corridor Sort Center" },
  IND622: { city: "Pudukkottai", facility: "Central TN Feeder Depot" },
  IND623: { city: "Ramanathapuram", facility: "Sethu Transit Facility" },
  IND624: { city: "Dindigul", facility: "Lock City Crossdock" },
  IND625: { city: "Madurai", facility: "Pandya Mega Linehaul Terminal" },
  IND626: { city: "Sivakasi", facility: "Virudhunagar Industrial Hub" },
  IND627: { city: "Tirunelveli", facility: "South TN Linehaul Terminal" },
  IND628: { city: "Thoothukudi", facility: "VO Chidambaranar Port Hub" },
  IND630: { city: "Karaikudi", facility: "Chettinad Feeder Depot" },
  IND632: { city: "Vellore", facility: "Palar Valley Freight Hub" },
  IND635: { city: "Hosur", facility: "SIPCOT Industrial Logistics Gateway" },
  IND638: { city: "Erode", facility: "Textile City Linehaul Terminal" },
  IND639: { city: "Karur", facility: "Textile Export Freight Hub" },
  IND641: { city: "Coimbatore", facility: "Western TN Mega Logistics Park" },
  IND643: { city: "Udhagamandalam", facility: "Nilgiris Hill Depot" },
  IND670: { city: "Kannur", facility: "Malabar Coastal Gateway" },
  IND673: { city: "Kozhikode", facility: "North Kerala Linehaul Hub" },
  IND679: { city: "Palakkad", facility: "Palakkad Gap Freight Terminal" },
  IND680: { city: "Thrissur", facility: "Cultural Capital Crossdock" },
  IND683: { city: "Aluva", facility: "Kochi Industrial & Air Cargo Hub" },
  IND712: { city: "Hooghly", facility: "Greater Kolkata Industrial Terminal" },
  IND713: { city: "Durgapur", facility: "Asansol-Durgapur Steel Corridor Hub" },
  IND722: { city: "Bankura", facility: "Rarh Bengal Crossdock" },
  IND723: { city: "Purulia", facility: "Chota Nagpur Feeder Depot" },
  IND732: { city: "Malda", facility: "North Bengal Linehaul Hub" },
  IND733: { city: "Raiganj", facility: "Uttar Dinajpur Transit Depot" },
  IND735: { city: "Jalpaiguri", facility: "Dooars Gateway Terminal" },
  IND736: { city: "Cooch Behar", facility: "North-East Border Hub" },
  IND741: { city: "Kalyani", facility: "Nadia Sortation Terminal" },
  IND742: { city: "Berhampore", facility: "Murshidabad Central Depot" },
  IND751: { city: "Bhubaneswar", facility: "Kalinga Mega Linehaul Hub" },
  IND754: { city: "Kendrapara", facility: "Mahanadi Delta Transit Facility" },
  IND764: { city: "Jeypore", facility: "Koraput Mineral Corridor Depot" },
  IND781: { city: "Guwahati", facility: "Brahmaputra Seven-Sisters Gateway" },
  IND784: { city: "Tezpur", facility: "North Bank Transit Depot" },
  IND785: { city: "Jorhat", facility: "Upper Assam Linehaul Hub" },
  IND786: { city: "Dibrugarh", facility: "Oil & Tea Corridor Terminal" },
  IND787: { city: "North Lakhimpur", facility: "Feeder Crossdock" },
  IND791: { city: "Itanagar", facility: "Arunachal Foothills Gateway" },
  IND792: { city: "Pasighat", facility: "Siang Valley Transit Facility" },
  IND802: { city: "Ara", facility: "Bhojpur Transit Terminal" },
  IND803: { city: "Bihar Sharif", facility: "Nalanda Linehaul Depot" },
  IND804: { city: "Jehanabad", facility: "Magadh Feeder Facility" },
  IND805: { city: "Nawada", facility: "South Bihar Crossdock" },
  IND814: { city: "Deoghar", facility: "Santhal Parganas Linehaul Hub" },
  IND815: { city: "Giridih", facility: "Parasnath Sort Facility" },
  IND816: { city: "Sahibganj", facility: "Ganga Inland Port Crossdock" },
  IND821: { city: "Sasaram", facility: "Grand Trunk Corridor Depot" },
  IND825: { city: "Hazaribagh", facility: "Chota Nagpur Transit Terminal" },
  IND826: { city: "Dhanbad", facility: "Coalfields Mega Linehaul Hub" },
  IND829: { city: "Ramgarh", facility: "Industrial Valley Feeder Depot" },
  IND834: { city: "Ranchi", facility: "Jharkhand Central Linehaul Gateway" },
  IND842: { city: "Muzaffarpur", facility: "North Bihar Mega Hub" },
  IND843: { city: "Sitamarhi", facility: "Border Transit Depot" },
  IND845: { city: "Bettiah", facility: "Champaran Linehaul Facility" },
  IND847: { city: "Darbhanga", facility: "Mithilanchal Air & Rail Terminal" },
  IND848: { city: "Samastipur", facility: "North Bihar Railway Hub" },
  IND851: { city: "Begusarai", facility: "Industrial Linehaul Hub" },
  IND852: { city: "Saharsa", facility: "Kosi Valley Transit Depot" },
  IND853: { city: "Khagaria", facility: "Central Bihar Crossdock" },
  IND854: { city: "Purnea", facility: "Eastern Bihar Gateway Terminal" },

  // 2-Digit Regional Fallbacks (IND11 - IND85)
  IND11: { city: "Delhi", facility: "Central Air & Linehaul Gateway" },
  IND12: { city: "Faridabad", facility: "Industrial Sort Center" },
  IND13: { city: "Gurgaon", facility: "National Logistics Hub" },
  IND14: { city: "Ludhiana", facility: "Punjab Linehaul Terminal" },
  IND15: { city: "Bathinda", facility: "Feeder Crossdock" },
  IND16: { city: "Chandigarh", facility: "Tri-City Consolidation Center" },
  IND17: { city: "Shimla", facility: "Hill Feeder Depot" },
  IND18: { city: "Jammu", facility: "Transit Terminal" },
  IND19: { city: "Srinagar", facility: "Valley Gateway" },
  IND20: { city: "Noida", facility: "NCR Distribution Park" },
  IND21: { city: "Prayagraj", facility: "Central UP Terminal" },
  IND22: { city: "Varanasi", facility: "Eastern UP Linehaul Hub" },
  IND23: { city: "Mirzapur", facility: "Transit Depot" },
  IND24: { city: "Dehradun", facility: "Uttarakhand Gateway" },
  IND25: { city: "Meerut", facility: "Western UP Sort Center" },
  IND26: { city: "Bareilly", facility: "Rohilkhand Hub" },
  IND27: { city: "Gorakhpur", facility: "North-Eastern UP Depot" },
  IND28: { city: "Agra", facility: "Taj Express Consolidation" },
  IND30: { city: "Jaipur", facility: "Rajasthan Regional Gateway" },
  IND31: { city: "Udaipur", facility: "Mewar Transit Terminal" },
  IND32: { city: "Kota", facility: "Chambal Sort Depot" },
  IND33: { city: "Bikaner", facility: "Thar Forwarding Hub" },
  IND34: { city: "Jodhpur", facility: "Marwar Logistics Facility" },
  IND36: { city: "Rajkot", facility: "Saurashtra Hub" },
  IND37: { city: "Gandhidham", facility: "Kandla Port Corridor Hub" },
  IND38: { city: "Ahmedabad", facility: "Western Mega Sortation Center" },
  IND39: { city: "Surat", facility: "South Gujarat Linehaul Hub" },
  IND40: { city: "Mumbai", facility: "JNPT Port & Air Freight Gateway" },
  IND41: { city: "Pune", facility: "Linehaul Fulfillment Hub" },
  IND42: { city: "Nashik", facility: "Khandesh Transit Terminal" },
  IND43: { city: "Chhatrapati Sambhajinagar", facility: "Marathwada Hub" },
  IND44: { city: "Nagpur", facility: "Zero-Mile Multi-Modal Mega Hub" },
  IND45: { city: "Indore", facility: "Malwa Regional Sort Center" },
  IND46: { city: "Bhopal", facility: "Central MP Linehaul Terminal" },
  IND47: { city: "Gwalior", facility: "Chambal Feeder Depot" },
  IND48: { city: "Jabalpur", facility: "Mahakoshal Transit Center" },
  IND49: { city: "Raipur", facility: "Chhattisgarh Central Hub" },
  IND50: { city: "Hyderabad", facility: "Deccan Air Cargo & Linehaul Hub" },
  IND51: { city: "Kurnool", facility: "Rayalaseema Transit Depot" },
  IND52: { city: "Vijayawada", facility: "Coastal Andhra Gateway" },
  IND53: { city: "Visakhapatnam", facility: "Port Logistics Facility" },
  IND56: { city: "Bengaluru", facility: "South India Mega Fulfillment Hub" },
  IND57: { city: "Mangalore", facility: "Coastal Karnataka Terminal" },
  IND58: { city: "Hubli", facility: "North Karnataka Crossdock" },
  IND59: { city: "Belgaum", facility: "Border Transit Center" },
  IND60: { city: "Chennai", facility: "Chennai Harbor & Linehaul Hub" },
  IND61: { city: "Tiruchirappalli", facility: "Central TN Feeder Depot" },
  IND62: { city: "Madurai", facility: "Pandya Linehaul Terminal" },
  IND63: { city: "Salem", facility: "Kongu Transit Hub" },
  IND64: { city: "Coimbatore", facility: "Western TN Logistics Park" },
  IND67: { city: "Kozhikode", facility: "Malabar Sortation Hub" },
  IND68: { city: "Kochi", facility: "Vallarpadam Port Corridor Terminal" },
  IND69: { city: "Thiruvananthapuram", facility: "Travancore Gateway" },
  IND70: { city: "Kolkata", facility: "Eastern Regional Air & Rail Hub" },
  IND71: { city: "Howrah", facility: "Rail Freight Terminal" },
  IND72: { city: "Kharagpur", facility: "South Bengal Crossdock" },
  IND73: { city: "Siliguri", facility: "Chicken's Neck North-East Gateway" },
  IND74: { city: "Kolkata / Nadia", facility: "Bengal North Linehaul Gateway" },
  IND75: { city: "Bhubaneswar", facility: "Kalinga Linehaul Hub" },
  IND76: { city: "Cuttack", facility: "Mahanadi Feeder Terminal" },
  IND77: { city: "Rourkela", facility: "Steel Corridor Depot" },
  IND78: { city: "Guwahati", facility: "Seven-Sisters Linehaul Hub" },
  IND79: { city: "Agartala", facility: "Tripura Forwarding Depot" },
  IND80: { city: "Patna", facility: "Magadh Regional Hub" },
  IND81: { city: "Bhagalpur", facility: "East Bihar Feeder Depot" },
  IND82: { city: "Gaya", facility: "Grand Trunk Transit Terminal" },
  IND83: { city: "Ranchi", facility: "Jharkhand Central Hub" },
  IND84: { city: "Dhanbad", facility: "Coal Belt Crossdock" },
  IND85: { city: "Jamshedpur", facility: "Industrial Freight Terminal" },
};

/**
 * Resolves an Indian PIN-code node ID into an authentic logistics hub label.
 * Preserves the full 6-digit PIN and facility unit suffix.
 * e.g. "IND421302AAG" -> "Bhiwandi MMR North Mega Logistics Hub (PIN 421302 • Unit AAG)"
 */
export function formatNodeName(nodeId: string | null | undefined): string {
  if (!nodeId) return "Unknown Facility";

  // Match full Indian Postal PIN pattern: IND + 6 digits + optional unit suffix (e.g. IND421302AAG)
  const fullMatch = nodeId.match(/^IND(\d{6})([A-Za-z0-9]{2,4})?/i);
  if (fullMatch) {
    const pin6 = fullMatch[1];
    const unit = fullMatch[2] ? fullMatch[2].toUpperCase() : null;
    const pin3 = pin6.slice(0, 3);
    const pin2 = pin6.slice(0, 2);
    const entry = PIN_ZONE_DIRECTORY[`IND${pin3}`] || PIN_ZONE_DIRECTORY[`IND${pin2}`];
    const unitStr = unit ? ` • Unit ${unit}` : "";
    if (entry) {
      return `${entry.city} ${entry.facility} (PIN ${pin6}${unitStr})`;
    }
    return `Facility (PIN ${pin6}${unitStr})`;
  }

  // Match 3-digit prefix first (e.g. IND403), then 2-digit prefix (e.g. IND40)
  const match3 = nodeId.match(/^IND(\d{3})/i);
  if (match3 && PIN_ZONE_DIRECTORY[`IND${match3[1]}`]) {
    const entry = PIN_ZONE_DIRECTORY[`IND${match3[1]}`];
    return `${entry.city} ${entry.facility} [IND${match3[1]}]`;
  }

  const match2 = nodeId.match(/^IND(\d{2})/i);
  if (match2 && PIN_ZONE_DIRECTORY[`IND${match2[1]}`]) {
    const entry = PIN_ZONE_DIRECTORY[`IND${match2[1]}`];
    return `${entry.city} ${entry.facility} [IND${match2[1]}]`;
  }

  // Fallback for clean unmapped nodes
  return nodeId;
}

/**
 * Formats a stage corridor (Origin -> Destination) or parses a corridor ID (e.g. CORRIDOR_IND403_IND110).
 * Disambiguates corridors when origin and destination share the same regional city.
 */
export function formatCorridorName(fromNodeOrRoute: string | null | undefined, toNode?: string): string {
  if (!fromNodeOrRoute) return "Corridor Transit";

  if (!toNode && fromNodeOrRoute.startsWith("CORRIDOR_")) {
    const parts = fromNodeOrRoute.replace("CORRIDOR_", "").split("_");
    if (parts.length >= 2) {
      return formatCorridorName(parts[0], parts[1]);
    }
  }

  const getCity = (node: string) => {
    const m6 = node.match(/^IND(\d{6})/i);
    if (m6) {
      const p3 = m6[1].slice(0, 3);
      const p2 = m6[1].slice(0, 2);
      if (PIN_ZONE_DIRECTORY[`IND${p3}`]) return PIN_ZONE_DIRECTORY[`IND${p3}`].city;
      if (PIN_ZONE_DIRECTORY[`IND${p2}`]) return PIN_ZONE_DIRECTORY[`IND${p2}`].city;
    }
    const m3 = node.match(/^IND(\d{3})/i);
    if (m3 && PIN_ZONE_DIRECTORY[`IND${m3[1]}`]) return PIN_ZONE_DIRECTORY[`IND${m3[1]}`].city;
    const m2 = node.match(/^IND(\d{2})/i);
    if (m2 && PIN_ZONE_DIRECTORY[`IND${m2[1]}`]) return PIN_ZONE_DIRECTORY[`IND${m2[1]}`].city;
    return node;
  };

  const origin = getCity(fromNodeOrRoute);
  let dest = toNode ? getCity(toNode) : "";
  if (dest && origin === dest && fromNodeOrRoute !== toNode) {
    const mOrig = fromNodeOrRoute.match(/\d{6}/);
    const mDest = toNode.match(/\d{6}/);
    const origCode = mOrig ? mOrig[0] : (fromNodeOrRoute.match(/\d{3}/)?.[0] || "");
    const destCode = mDest ? mDest[0] : (toNode.match(/\d{3}/)?.[0] || "");
    const origSuffix = origCode ? ` (${origCode})` : "";
    const destSuffix = destCode ? ` (${destCode})` : "";
    return `${origin}${origSuffix} → ${dest}${destSuffix}`;
  }
  return dest ? `${origin} → ${dest}` : origin;
}

const FEATURE_NAME_DIRECTORY: Record<string, string> = {
  accumulated_delay_at_stage_s: "Accumulated Upstream Delay",
  delay_velocity: "Delay Velocity",
  remaining_schedule_slack_ratio: "Remaining Schedule Slack Ratio",
  upstream_dwell_zscore: "Upstream Dwell Z-Score",
  prev_alpha_k: "Upstream Propagation Multiplier (α)",
  projected_arrival_hour_sin: "Arrival Hour Cycle (Sin)",
  projected_arrival_hour_cos: "Arrival Hour Cycle (Cos)",
  is_weekend_arrival: "Weekend Arrival Flag",
  hours_until_next_cutoff: "Hours to Shift Cutoff",
  node_arrival_density_24h: "Hub Arrival Density (24h)",
  queue_util_ratio: "Queue Utilization Ratio",
  queue_utilization_ratio: "Queue Utilization Ratio",
  littles_law_queue_proxy: "Queue Pressure (Little's Law)",
  congestion_x_baseline_dwell: "Congestion × Scheduled Dwell",
  corridor_detour_index: "Corridor Detour Ratio",
  route_hist_delay_rate: "Historical Route Delay Rate",
  route_duration_cv: "Route Duration Variance (CV)",
  carrier_reliability_score: "Carrier Reliability Score",
  sla_allowance: "Contracted SLA Buffer Allowance",
  delay_to_sla_ratio: "Accumulated Delay to SLA Ratio",
  stage_sequence: "Stage Sequence Number",
  is_dwell_stage: "Hub Dwell Stage Flag",
};

/**
 * Maps raw snake_case model feature keys to clear, human-readable operational titles.
 */
export function formatFeatureName(featureKey: string | null | undefined): string {
  if (!featureKey) return "Feature Attribution";
  if (FEATURE_NAME_DIRECTORY[featureKey]) {
    return FEATURE_NAME_DIRECTORY[featureKey];
  }
  return featureKey
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

/** City-only label for dense lists; the full hub name stays available via formatNodeName. */
export function formatNodeCity(nodeId: string | null | undefined): string {
  if (!nodeId) return "Unknown";
  const m6 = nodeId.match(/^IND(\d{6})/i);
  const keys = m6 ? [`IND${m6[1].slice(0, 3)}`, `IND${m6[1].slice(0, 2)}`] : [];
  for (const k of keys) {
    if (PIN_ZONE_DIRECTORY[k]) return PIN_ZONE_DIRECTORY[k].city;
  }
  return nodeId;
}
