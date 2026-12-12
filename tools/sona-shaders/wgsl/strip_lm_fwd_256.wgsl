struct type_6_ {
    member: array<vec4<f32>>,
}

struct type_13_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_14_ {
    member: type_13_,
}

struct type_16_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_20_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_6_;
@group(0) @binding(3) 
var<storage> stage_params: type_6_;
var<workgroup> scan_scratch: array<f32, 1024>;
@group(0) @binding(5) 
var<storage, read_write> outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> aux_outputs: type_6_;

fn function_() {
    var phi_179_: vec4<f32>;
    var phi_192_: vec4<f32>;
    var phi_205_: vec4<f32>;
    var phi_218_: vec4<f32>;
    var phi_231_: vec4<f32>;
    var phi_244_: vec4<f32>;
    var phi_257_: vec4<f32>;
    var phi_270_: vec4<f32>;
    var phi_283_: vec4<f32>;
    var phi_296_: vec4<f32>;
    var phi_309_: vec4<f32>;
    var phi_322_: vec4<f32>;
    var phi_335_: vec4<f32>;
    var phi_349_: vec4<f32>;
    var phi_362_: vec4<f32>;
    var phi_403_: vec4<f32>;
    var phi_416_: vec4<f32>;
    var phi_429_: vec4<f32>;
    var phi_442_: vec4<f32>;
    var phi_9137_: bool;
    var phi_444_: vec4<f32>;
    var phi_447_: vec4<f32>;
    var phi_449_: vec4<f32>;
    var phi_451_: vec4<f32>;
    var phi_453_: u32;
    var phi_474_: u32;
    var phi_496_: bool;
    var phi_513_: bool;
    var phi_530_: bool;
    var phi_547_: bool;
    var phi_576_: bool;
    var phi_593_: bool;
    var phi_610_: bool;
    var phi_627_: bool;
    var phi_681_: bool;
    var phi_698_: bool;
    var phi_715_: bool;
    var phi_732_: bool;
    var phi_761_: bool;
    var phi_778_: bool;
    var phi_795_: bool;
    var phi_812_: bool;
    var phi_2590_: vec4<f32>;
    var phi_2602_: bool;
    var phi_2619_: bool;
    var phi_2636_: bool;
    var phi_2653_: bool;
    var phi_2675_: vec4<f32>;
    var phi_2687_: bool;
    var phi_2704_: bool;
    var phi_2721_: bool;
    var phi_2738_: bool;
    var phi_2745_: vec4<f32>;
    var phi_2298_: vec4<f32>;
    var phi_2311_: bool;
    var phi_2404_: bool;
    var phi_2444_: bool;
    var phi_2460_: bool;
    var phi_2476_: bool;
    var phi_2492_: bool;
    var phi_2521_: bool;
    var phi_2537_: bool;
    var phi_2553_: bool;
    var phi_2569_: bool;
    var phi_2338_: bool;
    var phi_2354_: bool;
    var phi_2370_: bool;
    var phi_2386_: bool;
    var phi_2577_: type_20_;
    var phi_2747_: type_20_;
    var phi_2749_: type_20_;
    var phi_2798_: vec4<f32>;
    var phi_2811_: vec4<f32>;
    var phi_2824_: vec4<f32>;
    var phi_2837_: vec4<f32>;
    var phi_2773_: vec4<f32>;
    var phi_2786_: vec4<f32>;
    var phi_2838_: vec4<f32>;
    var phi_2839_: vec4<f32>;
    var phi_2840_: vec4<f32>;
    var phi_2841_: vec4<f32>;
    var phi_2842_: vec4<f32>;
    var phi_2843_: vec4<f32>;
    var phi_2844_: vec4<f32>;
    var phi_2845_: vec4<f32>;
    var phi_2847_: vec4<f32>;
    var phi_2848_: vec4<f32>;
    var phi_2849_: vec4<f32>;
    var phi_2850_: vec4<f32>;
    var phi_2851_: bool;
    var phi_9092_: bool;
    var phi_2860_: vec4<f32>;
    var phi_2863_: vec4<f32>;
    var phi_2865_: vec4<f32>;
    var phi_2867_: vec4<f32>;
    var phi_2869_: vec4<f32>;
    var phi_2871_: vec4<f32>;
    var phi_2873_: vec4<f32>;
    var phi_2875_: vec4<f32>;
    var phi_2877_: vec4<f32>;
    var phi_2879_: vec4<f32>;
    var phi_2881_: u32;
    var phi_2899_: f32;
    var phi_3016_: bool;
    var phi_3022_: f32;
    var phi_3023_: f32;
    var phi_2964_: f32;
    var phi_2965_: f32;
    var phi_3024_: f32;
    var phi_3035_: f32;
    var phi_3152_: bool;
    var phi_3158_: f32;
    var phi_3159_: f32;
    var phi_3100_: f32;
    var phi_3101_: f32;
    var phi_3160_: f32;
    var phi_3171_: f32;
    var phi_3289_: bool;
    var phi_3295_: f32;
    var phi_3296_: f32;
    var phi_3237_: f32;
    var phi_3238_: f32;
    var phi_3297_: f32;
    var phi_3308_: f32;
    var phi_3426_: bool;
    var phi_3432_: f32;
    var phi_3433_: f32;
    var phi_3374_: f32;
    var phi_3375_: f32;
    var phi_3434_: f32;
    var phi_3445_: f32;
    var phi_3562_: bool;
    var phi_3568_: f32;
    var phi_3569_: f32;
    var phi_3510_: f32;
    var phi_3511_: f32;
    var phi_3570_: f32;
    var phi_3584_: f32;
    var phi_3595_: bool;
    var phi_3601_: f32;
    var phi_3618_: f32;
    var phi_3629_: bool;
    var phi_3635_: f32;
    var phi_3636_: f32;
    var phi_3654_: bool;
    var phi_3656_: bool;
    var phi_3657_: bool;
    var phi_3675_: f32;
    var phi_3686_: f32;
    var phi_3804_: bool;
    var phi_3810_: f32;
    var phi_3811_: f32;
    var phi_3752_: f32;
    var phi_3753_: f32;
    var phi_3812_: f32;
    var phi_3930_: bool;
    var phi_3936_: f32;
    var phi_3937_: f32;
    var phi_3878_: f32;
    var phi_3879_: f32;
    var phi_3938_: f32;
    var phi_4095_: bool;
    var phi_4101_: f32;
    var phi_4102_: f32;
    var phi_4043_: f32;
    var phi_4044_: f32;
    var phi_4103_: f32;
    var phi_4231_: bool;
    var phi_4237_: f32;
    var phi_4238_: f32;
    var phi_4179_: f32;
    var phi_4180_: f32;
    var phi_4239_: f32;
    var phi_4269_: type_16_;
    var phi_4280_: f32;
    var phi_4291_: f32;
    var phi_4437_: type_16_;
    var phi_4438_: type_16_;
    var phi_4544_: type_16_;
    var phi_4546_: u32;
    var phi_4549_: type_16_;
    var phi_4649_: type_16_;
    var phi_4651_: type_16_;
    var phi_4652_: bool;
    var phi_4656_: type_16_;
    var phi_4709_: type_16_;
    var phi_4547_: u32;
    var phi_4550_: type_16_;
    var phi_9022_: bool;
    var phi_4773_: array<f32, 2>;
    var phi_4796_: array<f32, 2>;
    var phi_4806_: u32;
    var phi_4807_: u32;
    var phi_4850_: bool;
    var phi_4867_: bool;
    var phi_4888_: vec4<f32>;
    var phi_4899_: vec4<f32>;
    var phi_4928_: bool;
    var phi_4944_: vec4<f32>;
    var phi_4955_: bool;
    var phi_4971_: vec4<f32>;
    var phi_4982_: bool;
    var phi_4998_: vec4<f32>;
    var phi_4999_: vec4<f32>;
    var phi_5000_: vec4<f32>;
    var phi_5001_: vec4<f32>;
    var phi_5015_: f32;
    var phi_5026_: f32;
    var phi_5144_: bool;
    var phi_5150_: f32;
    var phi_5151_: f32;
    var phi_5092_: f32;
    var phi_5093_: f32;
    var phi_5152_: f32;
    var phi_5270_: bool;
    var phi_5276_: f32;
    var phi_5277_: f32;
    var phi_5218_: f32;
    var phi_5219_: f32;
    var phi_5278_: f32;
    var phi_5435_: bool;
    var phi_5441_: f32;
    var phi_5442_: f32;
    var phi_5383_: f32;
    var phi_5384_: f32;
    var phi_5443_: f32;
    var phi_5571_: bool;
    var phi_5577_: f32;
    var phi_5578_: f32;
    var phi_5519_: f32;
    var phi_5520_: f32;
    var phi_5579_: f32;
    var phi_5609_: type_16_;
    var phi_5620_: f32;
    var phi_5631_: f32;
    var phi_5777_: type_16_;
    var phi_5778_: type_16_;
    var phi_5884_: type_16_;
    var phi_5886_: u32;
    var phi_5889_: type_16_;
    var phi_5989_: type_16_;
    var phi_5991_: type_16_;
    var phi_5992_: bool;
    var phi_5996_: type_16_;
    var phi_6049_: type_16_;
    var phi_5887_: u32;
    var phi_5890_: type_16_;
    var phi_9342_: bool;
    var phi_6113_: array<f32, 2>;
    var phi_6136_: array<f32, 2>;
    var phi_6146_: u32;
    var phi_6147_: u32;
    var phi_6190_: bool;
    var phi_6207_: bool;
    var phi_6228_: vec4<f32>;
    var phi_6239_: vec4<f32>;
    var phi_6268_: bool;
    var phi_6284_: vec4<f32>;
    var phi_6295_: bool;
    var phi_6311_: vec4<f32>;
    var phi_6322_: bool;
    var phi_6338_: vec4<f32>;
    var phi_6339_: vec4<f32>;
    var phi_6340_: vec4<f32>;
    var phi_6341_: vec4<f32>;
    var phi_9468_: bool;
    var phi_6342_: vec4<f32>;
    var phi_6343_: vec4<f32>;
    var phi_6344_: vec4<f32>;
    var phi_6345_: vec4<f32>;
    var phi_6346_: vec4<f32>;
    var phi_9467_: bool;
    var phi_6347_: vec4<f32>;
    var phi_6348_: vec4<f32>;
    var phi_6349_: vec4<f32>;
    var phi_6350_: vec4<f32>;
    var phi_6351_: vec4<f32>;
    var phi_6352_: vec4<f32>;
    var phi_6353_: vec4<f32>;
    var phi_6354_: vec4<f32>;
    var phi_6355_: vec4<f32>;
    var phi_6356_: vec4<f32>;
    var phi_9466_: bool;
    var phi_6357_: vec4<f32>;
    var phi_6358_: vec4<f32>;
    var phi_6359_: vec4<f32>;
    var phi_6360_: vec4<f32>;
    var phi_6361_: vec4<f32>;
    var phi_6362_: vec4<f32>;
    var phi_6363_: vec4<f32>;
    var phi_6364_: vec4<f32>;
    var phi_6365_: vec4<f32>;
    var phi_6366_: vec4<f32>;
    var phi_6367_: bool;
    var phi_6760_: f32;
    var phi_6771_: f32;
    var phi_6783_: f32;
    var phi_6794_: f32;
    var phi_6807_: f32;
    var phi_6812_: f32;
    var phi_6817_: f32;
    var phi_6822_: f32;
    var phi_6847_: f32;
    var phi_6848_: f32;
    var phi_6849_: f32;
    var phi_6850_: f32;
    var phi_6851_: f32;
    var phi_6852_: f32;
    var phi_6853_: f32;
    var phi_6854_: f32;
    var phi_6883_: f32;
    var phi_6886_: f32;
    var phi_6888_: f32;
    var phi_6890_: f32;
    var phi_6892_: u32;
    var phi_6894_: f32;
    var phi_6896_: f32;
    var phi_6898_: f32;
    var phi_6900_: f32;
    var phi_6961_: f32;
    var phi_6962_: f32;
    var phi_6963_: f32;
    var phi_6964_: f32;
    var phi_6884_: f32;
    var phi_6887_: f32;
    var phi_6889_: f32;
    var phi_6891_: f32;
    var phi_6893_: u32;
    var phi_6895_: f32;
    var phi_6897_: f32;
    var phi_6899_: f32;
    var phi_6901_: f32;
    var phi_9452_: bool;
    var phi_7044_: array<f32, 2>;
    var phi_7045_: array<f32, 2>;
    var phi_7055_: u32;
    var phi_7073_: bool;
    var phi_7097_: bool;
    var phi_7122_: bool;
    var phi_7146_: bool;
    var phi_7153_: array<f32, 2>;
    var phi_7154_: array<f32, 2>;
    var phi_7166_: vec4<f32>;
    var phi_7178_: vec4<f32>;
    var phi_7190_: vec4<f32>;
    var phi_7202_: vec4<f32>;
    var phi_7231_: bool;
    var phi_7247_: vec4<f32>;
    var phi_7258_: bool;
    var phi_7274_: vec4<f32>;
    var phi_7285_: bool;
    var phi_7301_: vec4<f32>;
    var phi_7327_: bool;
    var phi_7343_: vec4<f32>;
    var phi_7354_: bool;
    var phi_7370_: vec4<f32>;
    var phi_7381_: bool;
    var phi_7397_: vec4<f32>;
    var phi_7398_: vec4<f32>;
    var phi_7399_: vec4<f32>;
    var phi_7400_: vec4<f32>;
    var phi_7401_: vec4<f32>;
    var phi_7402_: vec4<f32>;
    var phi_7403_: vec4<f32>;
    var phi_6400_: f32;
    var phi_6411_: f32;
    var phi_6424_: f32;
    var phi_6429_: f32;
    var phi_6446_: f32;
    var phi_6447_: f32;
    var phi_6448_: f32;
    var phi_6449_: f32;
    var phi_6464_: f32;
    var phi_6467_: f32;
    var phi_6469_: f32;
    var phi_6471_: f32;
    var phi_6473_: u32;
    var phi_6475_: f32;
    var phi_6477_: f32;
    var phi_6514_: f32;
    var phi_6515_: f32;
    var phi_6465_: f32;
    var phi_6468_: f32;
    var phi_6470_: f32;
    var phi_6472_: f32;
    var phi_6474_: u32;
    var phi_6476_: f32;
    var phi_6478_: f32;
    var phi_9492_: bool;
    var phi_6564_: array<f32, 2>;
    var phi_6574_: u32;
    var phi_6592_: bool;
    var phi_6616_: bool;
    var phi_6623_: array<f32, 2>;
    var phi_6635_: vec4<f32>;
    var phi_6647_: vec4<f32>;
    var phi_6676_: bool;
    var phi_6692_: vec4<f32>;
    var phi_6703_: bool;
    var phi_6719_: vec4<f32>;
    var phi_6730_: bool;
    var phi_6746_: vec4<f32>;
    var phi_6747_: vec4<f32>;
    var phi_6748_: vec4<f32>;
    var phi_6749_: vec4<f32>;
    var phi_9505_: bool;
    var phi_7404_: vec4<f32>;
    var phi_7405_: vec4<f32>;
    var phi_7406_: vec4<f32>;
    var phi_7407_: vec4<f32>;
    var phi_7408_: vec4<f32>;
    var phi_7409_: vec4<f32>;
    var phi_7410_: vec4<f32>;
    var phi_7411_: vec4<f32>;
    var phi_7412_: vec4<f32>;
    var phi_7413_: vec4<f32>;
    var phi_9504_: bool;
    var phi_7414_: vec4<f32>;
    var phi_7415_: vec4<f32>;
    var phi_7416_: vec4<f32>;
    var phi_7417_: vec4<f32>;
    var phi_7418_: vec4<f32>;
    var phi_7419_: vec4<f32>;
    var phi_7420_: vec4<f32>;
    var phi_7421_: vec4<f32>;
    var phi_7422_: vec4<f32>;
    var phi_7423_: vec4<f32>;
    var phi_9503_: bool;
    var phi_2861_: vec4<f32>;
    var phi_2864_: vec4<f32>;
    var phi_2866_: vec4<f32>;
    var phi_2868_: vec4<f32>;
    var phi_2870_: vec4<f32>;
    var phi_2872_: vec4<f32>;
    var phi_2874_: vec4<f32>;
    var phi_2876_: vec4<f32>;
    var phi_2878_: vec4<f32>;
    var phi_2880_: vec4<f32>;
    var phi_2882_: u32;
    var phi_9502_: bool;
    var local: vec4<f32>;
    var local_1_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_7555_: bool;
    var phi_7571_: bool;
    var phi_7587_: bool;
    var phi_7603_: bool;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var phi_7850_: bool;
    var phi_7866_: bool;
    var phi_7882_: bool;
    var phi_7898_: bool;
    var phi_7914_: bool;
    var phi_7930_: bool;
    var phi_7946_: bool;
    var phi_7962_: bool;
    var phi_8022_: bool;
    var phi_8038_: bool;
    var phi_8054_: bool;
    var phi_8070_: bool;
    var phi_8087_: bool;
    var phi_8103_: bool;
    var phi_8119_: bool;
    var phi_8135_: bool;
    var phi_8195_: bool;
    var phi_8211_: bool;
    var phi_8227_: bool;
    var phi_8243_: bool;
    var phi_8366_: bool;
    var phi_8372_: f32;
    var phi_8373_: f32;
    var phi_8314_: f32;
    var phi_8315_: f32;
    var phi_8374_: f32;
    var phi_8410_: bool;
    var phi_8426_: bool;
    var phi_8442_: bool;
    var phi_8458_: bool;
    var phi_8487_: bool;
    var phi_8503_: bool;
    var phi_8519_: bool;
    var phi_8535_: bool;
    var phi_8543_: type_20_;
    var phi_7623_: bool;
    var phi_7639_: bool;
    var phi_7655_: bool;
    var phi_7671_: bool;
    var phi_7731_: bool;
    var phi_7747_: bool;
    var phi_7763_: bool;
    var phi_7779_: bool;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var phi_849_: vec4<f32>;
    var phi_850_: vec4<f32>;
    var phi_866_: bool;
    var phi_872_: f32;
    var phi_889_: bool;
    var phi_895_: f32;
    var phi_896_: f32;
    var phi_9583_: bool;
    var phi_903_: vec4<f32>;
    var phi_906_: vec4<f32>;
    var phi_908_: vec4<f32>;
    var phi_910_: vec4<f32>;
    var phi_912_: vec4<f32>;
    var phi_914_: vec4<f32>;
    var phi_916_: vec4<f32>;
    var phi_918_: vec4<f32>;
    var phi_920_: f32;
    var phi_922_: f32;
    var phi_924_: u32;
    var phi_942_: f32;
    var phi_1059_: bool;
    var phi_1065_: f32;
    var phi_1066_: f32;
    var phi_1007_: f32;
    var phi_1008_: f32;
    var phi_1067_: f32;
    var phi_1078_: f32;
    var phi_1195_: bool;
    var phi_1201_: f32;
    var phi_1202_: f32;
    var phi_1143_: f32;
    var phi_1144_: f32;
    var phi_1203_: f32;
    var phi_1582_: f32;
    var phi_1593_: f32;
    var phi_1605_: f32;
    var phi_1616_: f32;
    var phi_1629_: f32;
    var phi_1634_: f32;
    var phi_1639_: f32;
    var phi_1644_: f32;
    var phi_1669_: f32;
    var phi_1670_: f32;
    var phi_1671_: f32;
    var phi_1672_: f32;
    var phi_1673_: f32;
    var phi_1674_: f32;
    var phi_1675_: f32;
    var phi_1676_: f32;
    var phi_1705_: f32;
    var phi_1708_: f32;
    var phi_1710_: f32;
    var phi_1712_: f32;
    var phi_1714_: u32;
    var phi_1716_: f32;
    var phi_1718_: f32;
    var phi_1720_: f32;
    var phi_1722_: f32;
    var phi_1783_: f32;
    var phi_1784_: f32;
    var phi_1785_: f32;
    var phi_1786_: f32;
    var phi_1706_: f32;
    var phi_1709_: f32;
    var phi_1711_: f32;
    var phi_1713_: f32;
    var phi_1715_: u32;
    var phi_1717_: f32;
    var phi_1719_: f32;
    var phi_1721_: f32;
    var phi_1723_: f32;
    var phi_9559_: bool;
    var phi_1866_: array<f32, 2>;
    var phi_1867_: array<f32, 2>;
    var phi_1877_: u32;
    var phi_1895_: bool;
    var phi_1919_: bool;
    var phi_1944_: bool;
    var phi_1968_: bool;
    var phi_1975_: array<f32, 2>;
    var phi_1976_: array<f32, 2>;
    var phi_1988_: vec4<f32>;
    var phi_2000_: vec4<f32>;
    var phi_2012_: vec4<f32>;
    var phi_2024_: vec4<f32>;
    var phi_2050_: bool;
    var phi_2066_: vec4<f32>;
    var phi_2077_: bool;
    var phi_2093_: vec4<f32>;
    var phi_2106_: bool;
    var phi_2134_: bool;
    var phi_2150_: vec4<f32>;
    var phi_2161_: bool;
    var phi_2177_: vec4<f32>;
    var phi_2190_: bool;
    var phi_2196_: vec4<f32>;
    var phi_2197_: vec4<f32>;
    var phi_2198_: vec4<f32>;
    var phi_2199_: vec4<f32>;
    var phi_2200_: f32;
    var phi_2201_: f32;
    var phi_1234_: f32;
    var phi_1245_: f32;
    var phi_1258_: f32;
    var phi_1263_: f32;
    var phi_1280_: f32;
    var phi_1281_: f32;
    var phi_1282_: f32;
    var phi_1283_: f32;
    var phi_1298_: f32;
    var phi_1301_: f32;
    var phi_1303_: f32;
    var phi_1305_: f32;
    var phi_1307_: u32;
    var phi_1309_: f32;
    var phi_1311_: f32;
    var phi_1348_: f32;
    var phi_1349_: f32;
    var phi_1299_: f32;
    var phi_1302_: f32;
    var phi_1304_: f32;
    var phi_1306_: f32;
    var phi_1308_: u32;
    var phi_1310_: f32;
    var phi_1312_: f32;
    var phi_9620_: bool;
    var phi_1398_: array<f32, 2>;
    var phi_1408_: u32;
    var phi_1426_: bool;
    var phi_1450_: bool;
    var phi_1457_: array<f32, 2>;
    var phi_1469_: vec4<f32>;
    var phi_1481_: vec4<f32>;
    var phi_1507_: bool;
    var phi_1523_: vec4<f32>;
    var phi_1534_: bool;
    var phi_1550_: vec4<f32>;
    var phi_1563_: bool;
    var phi_1569_: vec4<f32>;
    var phi_1570_: vec4<f32>;
    var phi_1571_: f32;
    var phi_9632_: bool;
    var phi_2202_: vec4<f32>;
    var phi_2203_: vec4<f32>;
    var phi_2204_: vec4<f32>;
    var phi_2205_: vec4<f32>;
    var phi_2206_: vec4<f32>;
    var phi_2207_: vec4<f32>;
    var phi_2208_: vec4<f32>;
    var phi_2209_: vec4<f32>;
    var phi_2210_: f32;
    var phi_2211_: f32;
    var phi_9631_: bool;
    var phi_904_: vec4<f32>;
    var phi_907_: vec4<f32>;
    var phi_909_: vec4<f32>;
    var phi_911_: vec4<f32>;
    var phi_913_: vec4<f32>;
    var phi_915_: vec4<f32>;
    var phi_917_: vec4<f32>;
    var phi_919_: vec4<f32>;
    var phi_921_: f32;
    var phi_923_: f32;
    var phi_925_: u32;
    var phi_9630_: bool;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var local_32_: f32;
    var local_33_: f32;
    var phi_9685_: bool;
    var phi_8639_: vec4<f32>;
    var phi_8640_: vec4<f32>;
    var phi_8641_: vec4<f32>;
    var phi_8642_: vec4<f32>;
    var phi_9684_: bool;
    var phi_445_: vec4<f32>;
    var phi_448_: vec4<f32>;
    var phi_450_: vec4<f32>;
    var phi_452_: vec4<f32>;
    var phi_454_: u32;
    var phi_9683_: bool;
    var local_34_: vec4<f32>;
    var phi_8661_: bool;
    var local_35_: vec4<f32>;
    var phi_8678_: bool;
    var local_36_: vec4<f32>;
    var phi_8695_: bool;
    var local_37_: vec4<f32>;
    var phi_8712_: bool;
    var local_38_: vec4<f32>;
    var phi_8741_: bool;
    var local_39_: vec4<f32>;
    var phi_8758_: bool;
    var local_40_: vec4<f32>;
    var phi_8775_: bool;
    var local_41_: vec4<f32>;
    var phi_8792_: bool;
    var local_42_: vec4<f32>;
    var phi_8846_: bool;
    var local_43_: vec4<f32>;
    var phi_8863_: bool;
    var local_44_: vec4<f32>;
    var phi_8880_: bool;
    var local_45_: vec4<f32>;
    var phi_8897_: bool;
    var local_46_: vec4<f32>;
    var phi_8926_: bool;
    var local_47_: vec4<f32>;
    var phi_8943_: bool;
    var local_48_: vec4<f32>;
    var phi_8960_: bool;
    var local_49_: vec4<f32>;
    var phi_8977_: bool;
    var local_50_: vec4<f32>;
    var local_51_: vec4<f32>;
    var local_52_: vec4<f32>;
    var local_53_: vec4<f32>;
    var local_54_: vec4<f32>;
    var local_55_: vec4<f32>;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e80_ = wg_id_1_;
            let _e81_ = local_id_1_;
            let _e83_ = arrayLength((&inputs.member));
            let _e85_ = arrayLength((&mod_inputs.member));
            let _e87_ = arrayLength((&stage_params.member));
            let _e89_ = arrayLength((&tile_checkpoints.member));
            let _e91_ = arrayLength((&outputs.member));
            let _e93_ = arrayLength((&aux_outputs.member));
            let _e95_ = (_e81_.x & 255u);
            let _e100_ = uniforms.member.member_2_;
            let _e103_ = uniforms.member.member_3_;
            let _e106_ = uniforms.member.member;
            let _e109_ = uniforms.member.member_1_;
            if (_e80_.y >= _e100_) {
            } else {
                if (_e80_.z >= _e103_) {
                } else {
                    if (_e109_ == 0u) {
                    } else {
                        if (_e106_ == 0u) {
                        } else {
                            let _e115_ = ((_e80_.z * _e100_) + _e80_.y);
                            let _e118_ = uniforms.member.member_7_;
                            let _e120_ = ((_e118_ & 1u) != 0u);
                            let _e124_ = ((_e118_ & 4u) != 0u);
                            let _e127_ = uniforms.member.member_6_;
                            let _e128_ = select(2u, 1u, _e120_);
                            let _e129_ = select(6u, 3u, _e120_);
                            let _e130_ = select(4u, 2u, _e120_);
                            let _e131_ = (_e115_ * 16u);
                            let _e132_ = (_e131_ < _e87_);
                            if _e132_ {
                                if _e132_ {
                                } else {
                                    break;
                                }
                                let _e135_ = stage_params.member[_e131_];
                                phi_179_ = _e135_;
                            } else {
                                phi_179_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e137_ = phi_179_;
                            let _e138_ = (_e131_ + 1u);
                            let _e139_ = (_e138_ < _e87_);
                            if _e139_ {
                                if _e139_ {
                                } else {
                                    break;
                                }
                                let _e142_ = stage_params.member[_e138_];
                                phi_192_ = _e142_;
                            } else {
                                phi_192_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e144_ = phi_192_;
                            let _e145_ = (_e131_ + 2u);
                            let _e146_ = (_e145_ < _e87_);
                            if _e146_ {
                                if _e146_ {
                                } else {
                                    break;
                                }
                                let _e149_ = stage_params.member[_e145_];
                                phi_205_ = _e149_;
                            } else {
                                phi_205_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e151_ = phi_205_;
                            let _e152_ = (_e131_ + 3u);
                            let _e153_ = (_e152_ < _e87_);
                            if _e153_ {
                                if _e153_ {
                                } else {
                                    break;
                                }
                                let _e156_ = stage_params.member[_e152_];
                                phi_218_ = _e156_;
                            } else {
                                phi_218_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e158_ = phi_218_;
                            let _e159_ = (_e131_ + 4u);
                            let _e160_ = (_e159_ < _e87_);
                            if _e160_ {
                                if _e160_ {
                                } else {
                                    break;
                                }
                                let _e163_ = stage_params.member[_e159_];
                                phi_231_ = _e163_;
                            } else {
                                phi_231_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e165_ = phi_231_;
                            let _e166_ = (_e131_ + 5u);
                            let _e167_ = (_e166_ < _e87_);
                            if _e167_ {
                                if _e167_ {
                                } else {
                                    break;
                                }
                                let _e170_ = stage_params.member[_e166_];
                                phi_244_ = _e170_;
                            } else {
                                phi_244_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e172_ = phi_244_;
                            let _e173_ = (_e131_ + 6u);
                            let _e174_ = (_e173_ < _e87_);
                            if _e174_ {
                                if _e174_ {
                                } else {
                                    break;
                                }
                                let _e177_ = stage_params.member[_e173_];
                                phi_257_ = _e177_;
                            } else {
                                phi_257_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e179_ = phi_257_;
                            let _e180_ = (_e131_ + 7u);
                            let _e181_ = (_e180_ < _e87_);
                            if _e181_ {
                                if _e181_ {
                                } else {
                                    break;
                                }
                                let _e184_ = stage_params.member[_e180_];
                                phi_270_ = _e184_;
                            } else {
                                phi_270_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e186_ = phi_270_;
                            let _e187_ = (_e131_ + 8u);
                            let _e188_ = (_e187_ < _e87_);
                            if _e188_ {
                                if _e188_ {
                                } else {
                                    break;
                                }
                                let _e191_ = stage_params.member[_e187_];
                                phi_283_ = _e191_;
                            } else {
                                phi_283_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e193_ = phi_283_;
                            let _e194_ = (_e131_ + 9u);
                            let _e195_ = (_e194_ < _e87_);
                            if _e195_ {
                                if _e195_ {
                                } else {
                                    break;
                                }
                                let _e198_ = stage_params.member[_e194_];
                                phi_296_ = _e198_;
                            } else {
                                phi_296_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e200_ = phi_296_;
                            let _e201_ = (_e131_ + 10u);
                            let _e202_ = (_e201_ < _e87_);
                            if _e202_ {
                                if _e202_ {
                                } else {
                                    break;
                                }
                                let _e205_ = stage_params.member[_e201_];
                                phi_309_ = _e205_;
                            } else {
                                phi_309_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e207_ = phi_309_;
                            let _e208_ = (_e131_ + 11u);
                            let _e209_ = (_e208_ < _e87_);
                            if _e209_ {
                                if _e209_ {
                                } else {
                                    break;
                                }
                                let _e212_ = stage_params.member[_e208_];
                                phi_322_ = _e212_;
                            } else {
                                phi_322_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e214_ = phi_322_;
                            let _e215_ = (_e131_ + 12u);
                            let _e216_ = (_e215_ < _e87_);
                            if _e216_ {
                                if _e216_ {
                                } else {
                                    break;
                                }
                                let _e219_ = stage_params.member[_e215_];
                                phi_335_ = _e219_;
                            } else {
                                phi_335_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e221_ = phi_335_;
                            let _e223_ = (_e131_ + 13u);
                            let _e224_ = (_e223_ < _e87_);
                            if _e224_ {
                                if _e224_ {
                                } else {
                                    break;
                                }
                                let _e227_ = stage_params.member[_e223_];
                                phi_349_ = _e227_;
                            } else {
                                phi_349_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e229_ = phi_349_;
                            let _e230_ = (_e131_ + 14u);
                            let _e231_ = (_e230_ < _e87_);
                            if _e231_ {
                                if _e231_ {
                                } else {
                                    break;
                                }
                                let _e234_ = stage_params.member[_e230_];
                                phi_362_ = _e234_;
                            } else {
                                phi_362_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e236_ = phi_362_;
                            let _e239_ = ((_e115_ * (_e109_ + 1u)) * 4u);
                            let _e242_ = uniforms.member.member_5_;
                            let _e244_ = select(_e242_, _e109_, (_e242_ == 0u));
                            let _e247_ = uniforms.member.member_4_;
                            let _e250_ = (_e247_ + (_e80_.x * _e244_));
                            if (_e250_ >= _e109_) {
                            } else {
                                let _e252_ = (_e250_ + _e244_);
                                let _e254_ = select(_e109_, _e252_, (_e252_ < _e109_));
                                let _e256_ = (_e239_ + (_e250_ * 4u));
                                let _e257_ = (_e256_ < _e89_);
                                if _e257_ {
                                    if _e257_ {
                                    } else {
                                        break;
                                    }
                                    let _e260_ = tile_checkpoints.member[_e256_];
                                    phi_403_ = _e260_;
                                } else {
                                    phi_403_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e262_ = phi_403_;
                                let _e263_ = (_e256_ + 1u);
                                let _e264_ = (_e263_ < _e89_);
                                if _e264_ {
                                    if _e264_ {
                                    } else {
                                        break;
                                    }
                                    let _e267_ = tile_checkpoints.member[_e263_];
                                    phi_416_ = _e267_;
                                } else {
                                    phi_416_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e269_ = phi_416_;
                                let _e270_ = (_e256_ + 2u);
                                let _e271_ = (_e270_ < _e89_);
                                if _e271_ {
                                    if _e271_ {
                                    } else {
                                        break;
                                    }
                                    let _e274_ = tile_checkpoints.member[_e270_];
                                    phi_429_ = _e274_;
                                } else {
                                    phi_429_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e276_ = phi_429_;
                                let _e277_ = (_e256_ + 3u);
                                let _e278_ = (_e277_ < _e89_);
                                if _e278_ {
                                    if _e278_ {
                                    } else {
                                        break;
                                    }
                                    let _e281_ = tile_checkpoints.member[_e277_];
                                    phi_442_ = _e281_;
                                } else {
                                    phi_442_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e283_ = phi_442_;
                                phi_9137_ = false;
                                phi_444_ = _e283_;
                                phi_447_ = _e276_;
                                phi_449_ = _e269_;
                                phi_451_ = _e262_;
                                phi_453_ = _e250_;
                                loop {
                                    let _e285_ = phi_9137_;
                                    let _e287_ = phi_444_;
                                    let _e289_ = phi_447_;
                                    let _e291_ = phi_449_;
                                    let _e293_ = phi_451_;
                                    let _e295_ = phi_453_;
                                    local_34_ = _e293_;
                                    local_35_ = _e293_;
                                    local_36_ = _e293_;
                                    local_37_ = _e293_;
                                    local_38_ = _e291_;
                                    local_39_ = _e291_;
                                    local_40_ = _e291_;
                                    local_41_ = _e291_;
                                    local_42_ = _e289_;
                                    local_43_ = _e289_;
                                    local_44_ = _e289_;
                                    local_45_ = _e289_;
                                    local_46_ = _e287_;
                                    local_47_ = _e287_;
                                    local_48_ = _e287_;
                                    local_49_ = _e287_;
                                    let _e296_ = (_e295_ < _e254_);
                                    if _e296_ {
                                        let _e297_ = (_e295_ * 256u);
                                        let _e298_ = (_e297_ + _e95_);
                                        let _e299_ = (_e298_ < _e106_);
                                        if (_e297_ >= _e106_) {
                                            phi_474_ = 0u;
                                        } else {
                                            let _e301_ = (_e106_ - _e297_);
                                            phi_474_ = select(_e301_, 256u, (_e301_ > 256u));
                                        }
                                        let _e305_ = phi_474_;
                                        if (_e295_ > _e250_) {
                                            if (_e95_ == 0u) {
                                                let _e309_ = (_e239_ + (_e295_ * 4u));
                                                let _e311_ = bitcast<u32>(_e293_.x);
                                                let _e312_ = (_e311_ & 2139095040u);
                                                if (_e312_ == 2139095040u) {
                                                    phi_496_ = true;
                                                } else {
                                                    phi_496_ = (_e312_ == 0u);
                                                }
                                                let _e316_ = phi_496_;
                                                let _e320_ = bitcast<u32>(_e293_.y);
                                                let _e321_ = (_e320_ & 2139095040u);
                                                if (_e321_ == 2139095040u) {
                                                    phi_513_ = true;
                                                } else {
                                                    phi_513_ = (_e321_ == 0u);
                                                }
                                                let _e325_ = phi_513_;
                                                let _e329_ = bitcast<u32>(_e293_.z);
                                                let _e330_ = (_e329_ & 2139095040u);
                                                if (_e330_ == 2139095040u) {
                                                    phi_530_ = true;
                                                } else {
                                                    phi_530_ = (_e330_ == 0u);
                                                }
                                                let _e334_ = phi_530_;
                                                let _e338_ = bitcast<u32>(_e293_.w);
                                                let _e339_ = (_e338_ & 2139095040u);
                                                if (_e339_ == 2139095040u) {
                                                    phi_547_ = true;
                                                } else {
                                                    phi_547_ = (_e339_ == 0u);
                                                }
                                                let _e343_ = phi_547_;
                                                let _e347_ = (_e309_ < _e89_);
                                                if _e347_ {
                                                    if _e347_ {
                                                    } else {
                                                        phi_9683_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e309_] = vec4<f32>(bitcast<f32>(select(_e311_, 0u, _e316_)), bitcast<f32>(select(_e320_, 0u, _e325_)), bitcast<f32>(select(_e329_, 0u, _e334_)), bitcast<f32>(select(_e338_, 0u, _e343_)));
                                                }
                                                let _e350_ = (_e309_ + 1u);
                                                let _e352_ = bitcast<u32>(_e291_.x);
                                                let _e353_ = (_e352_ & 2139095040u);
                                                if (_e353_ == 2139095040u) {
                                                    phi_576_ = true;
                                                } else {
                                                    phi_576_ = (_e353_ == 0u);
                                                }
                                                let _e357_ = phi_576_;
                                                let _e361_ = bitcast<u32>(_e291_.y);
                                                let _e362_ = (_e361_ & 2139095040u);
                                                if (_e362_ == 2139095040u) {
                                                    phi_593_ = true;
                                                } else {
                                                    phi_593_ = (_e362_ == 0u);
                                                }
                                                let _e366_ = phi_593_;
                                                let _e370_ = bitcast<u32>(_e291_.z);
                                                let _e371_ = (_e370_ & 2139095040u);
                                                if (_e371_ == 2139095040u) {
                                                    phi_610_ = true;
                                                } else {
                                                    phi_610_ = (_e371_ == 0u);
                                                }
                                                let _e375_ = phi_610_;
                                                let _e379_ = bitcast<u32>(_e291_.w);
                                                let _e380_ = (_e379_ & 2139095040u);
                                                if (_e380_ == 2139095040u) {
                                                    phi_627_ = true;
                                                } else {
                                                    phi_627_ = (_e380_ == 0u);
                                                }
                                                let _e384_ = phi_627_;
                                                let _e388_ = (_e350_ < _e89_);
                                                if _e388_ {
                                                    if _e388_ {
                                                    } else {
                                                        phi_9683_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e350_] = vec4<f32>(bitcast<f32>(select(_e352_, 0u, _e357_)), bitcast<f32>(select(_e361_, 0u, _e366_)), bitcast<f32>(select(_e370_, 0u, _e375_)), bitcast<f32>(select(_e379_, 0u, _e384_)));
                                                }
                                                if _e120_ {
                                                    let _e473_ = (_e309_ + 2u);
                                                    let _e474_ = (_e473_ < _e89_);
                                                    if _e474_ {
                                                        if _e474_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e473_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e477_ = (_e309_ + 3u);
                                                    let _e478_ = (_e477_ < _e89_);
                                                    if _e478_ {
                                                        if _e478_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e477_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                } else {
                                                    let _e391_ = (_e309_ + 2u);
                                                    let _e393_ = bitcast<u32>(_e289_.x);
                                                    let _e394_ = (_e393_ & 2139095040u);
                                                    if (_e394_ == 2139095040u) {
                                                        phi_681_ = true;
                                                    } else {
                                                        phi_681_ = (_e394_ == 0u);
                                                    }
                                                    let _e398_ = phi_681_;
                                                    let _e402_ = bitcast<u32>(_e289_.y);
                                                    let _e403_ = (_e402_ & 2139095040u);
                                                    if (_e403_ == 2139095040u) {
                                                        phi_698_ = true;
                                                    } else {
                                                        phi_698_ = (_e403_ == 0u);
                                                    }
                                                    let _e407_ = phi_698_;
                                                    let _e411_ = bitcast<u32>(_e289_.z);
                                                    let _e412_ = (_e411_ & 2139095040u);
                                                    if (_e412_ == 2139095040u) {
                                                        phi_715_ = true;
                                                    } else {
                                                        phi_715_ = (_e412_ == 0u);
                                                    }
                                                    let _e416_ = phi_715_;
                                                    let _e420_ = bitcast<u32>(_e289_.w);
                                                    let _e421_ = (_e420_ & 2139095040u);
                                                    if (_e421_ == 2139095040u) {
                                                        phi_732_ = true;
                                                    } else {
                                                        phi_732_ = (_e421_ == 0u);
                                                    }
                                                    let _e425_ = phi_732_;
                                                    let _e429_ = (_e391_ < _e89_);
                                                    if _e429_ {
                                                        if _e429_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e391_] = vec4<f32>(bitcast<f32>(select(_e393_, 0u, _e398_)), bitcast<f32>(select(_e402_, 0u, _e407_)), bitcast<f32>(select(_e411_, 0u, _e416_)), bitcast<f32>(select(_e420_, 0u, _e425_)));
                                                    }
                                                    let _e432_ = (_e309_ + 3u);
                                                    let _e434_ = bitcast<u32>(_e287_.x);
                                                    let _e435_ = (_e434_ & 2139095040u);
                                                    if (_e435_ == 2139095040u) {
                                                        phi_761_ = true;
                                                    } else {
                                                        phi_761_ = (_e435_ == 0u);
                                                    }
                                                    let _e439_ = phi_761_;
                                                    let _e443_ = bitcast<u32>(_e287_.y);
                                                    let _e444_ = (_e443_ & 2139095040u);
                                                    if (_e444_ == 2139095040u) {
                                                        phi_778_ = true;
                                                    } else {
                                                        phi_778_ = (_e444_ == 0u);
                                                    }
                                                    let _e448_ = phi_778_;
                                                    let _e452_ = bitcast<u32>(_e287_.z);
                                                    let _e453_ = (_e452_ & 2139095040u);
                                                    if (_e453_ == 2139095040u) {
                                                        phi_795_ = true;
                                                    } else {
                                                        phi_795_ = (_e453_ == 0u);
                                                    }
                                                    let _e457_ = phi_795_;
                                                    let _e461_ = bitcast<u32>(_e287_.w);
                                                    let _e462_ = (_e461_ & 2139095040u);
                                                    if (_e462_ == 2139095040u) {
                                                        phi_812_ = true;
                                                    } else {
                                                        phi_812_ = (_e462_ == 0u);
                                                    }
                                                    let _e466_ = phi_812_;
                                                    let _e470_ = (_e432_ < _e89_);
                                                    if _e470_ {
                                                        if _e470_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e432_] = vec4<f32>(bitcast<f32>(select(_e434_, 0u, _e439_)), bitcast<f32>(select(_e443_, 0u, _e448_)), bitcast<f32>(select(_e452_, 0u, _e457_)), bitcast<f32>(select(_e461_, 0u, _e466_)));
                                                    }
                                                }
                                            }
                                        }
                                        workgroupBarrier();
                                        let _e482_ = ((_e115_ * _e106_) + _e298_);
                                        if (_e127_ == 3u) {
                                            if _e299_ {
                                                let _e4153_ = (_e482_ < _e83_);
                                                if _e4153_ {
                                                    if _e4153_ {
                                                    } else {
                                                        phi_9683_ = true;
                                                        break;
                                                    }
                                                    let _e4156_ = inputs.member[_e482_];
                                                    phi_849_ = _e4156_;
                                                } else {
                                                    phi_849_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4158_ = phi_849_;
                                                phi_850_ = _e4158_;
                                            } else {
                                                phi_850_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4160_ = phi_850_;
                                            if _e299_ {
                                                let _e4163_ = bitcast<u32>(_e4160_.x);
                                                let _e4164_ = (_e4163_ & 2139095040u);
                                                if (_e4164_ == 2139095040u) {
                                                    phi_866_ = true;
                                                } else {
                                                    phi_866_ = (_e4164_ == 0u);
                                                }
                                                let _e4168_ = phi_866_;
                                                phi_872_ = bitcast<f32>(select(_e4163_, 0u, _e4168_));
                                            } else {
                                                phi_872_ = 0f;
                                            }
                                            let _e4172_ = phi_872_;
                                            if _e299_ {
                                                if _e120_ {
                                                    phi_895_ = f32();
                                                } else {
                                                    let _e4173_ = bitcast<u32>(_e4160_.y);
                                                    let _e4174_ = (_e4173_ & 2139095040u);
                                                    if (_e4174_ == 2139095040u) {
                                                        phi_889_ = true;
                                                    } else {
                                                        phi_889_ = (_e4174_ == 0u);
                                                    }
                                                    let _e4178_ = phi_889_;
                                                    phi_895_ = bitcast<f32>(select(_e4173_, 0u, _e4178_));
                                                }
                                                let _e4182_ = phi_895_;
                                                phi_896_ = _e4182_;
                                            } else {
                                                phi_896_ = f32();
                                            }
                                            let _e4184_ = phi_896_;
                                            phi_9583_ = _e285_;
                                            phi_903_ = _e287_;
                                            phi_906_ = _e289_;
                                            phi_908_ = _e291_;
                                            phi_910_ = _e293_;
                                            phi_912_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_914_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_916_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_918_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_920_ = select(_e4184_, 0f, select(true, _e120_, _e299_));
                                            phi_922_ = _e4172_;
                                            phi_924_ = 0u;
                                            loop {
                                                let _e4188_ = phi_9583_;
                                                let _e4190_ = phi_903_;
                                                let _e4192_ = phi_906_;
                                                let _e4194_ = phi_908_;
                                                let _e4196_ = phi_910_;
                                                let _e4198_ = phi_912_;
                                                let _e4200_ = phi_914_;
                                                let _e4202_ = phi_916_;
                                                let _e4204_ = phi_918_;
                                                let _e4206_ = phi_920_;
                                                let _e4208_ = phi_922_;
                                                let _e4210_ = phi_924_;
                                                local_28_ = _e4204_;
                                                local_29_ = _e4202_;
                                                local_30_ = _e4200_;
                                                local_31_ = _e4198_;
                                                local_32_ = _e4208_;
                                                local_33_ = _e4206_;
                                                local_50_ = _e4190_;
                                                local_52_ = _e4192_;
                                                local_54_ = _e4194_;
                                                local_56_ = _e4196_;
                                                let _e4211_ = (_e4210_ < 4u);
                                                if _e4211_ {
                                                    let _e4212_ = (_e4210_ & 3u);
                                                    switch bitcast<i32>(_e4212_) {
                                                        case 0: {
                                                            phi_942_ = _e137_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_942_ = _e137_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_942_ = _e137_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_942_ = _e137_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4219_ = phi_942_;
                                                    let _e4220_ = bitcast<u32>(_e4219_);
                                                    let _e4221_ = (_e4220_ & 2139095040u);
                                                    let _e4222_ = (_e4221_ == 2139095040u);
                                                    if _e4222_ {
                                                        if ((_e4220_ & 2147483647u) > 2139095040u) {
                                                            phi_1008_ = 0.00001f;
                                                        } else {
                                                            if ((_e4220_ & 2147483648u) == 0u) {
                                                                phi_1007_ = 64f;
                                                            } else {
                                                                phi_1007_ = 0.00001f;
                                                            }
                                                            let _e4239_ = phi_1007_;
                                                            phi_1008_ = _e4239_;
                                                        }
                                                        let _e4241_ = phi_1008_;
                                                        phi_1067_ = _e4241_;
                                                    } else {
                                                        if (_e4219_ < 0.00001f) {
                                                            phi_1066_ = 0.00001f;
                                                        } else {
                                                            if (_e4219_ > 64f) {
                                                                phi_1065_ = 64f;
                                                            } else {
                                                                if _e4222_ {
                                                                    phi_1059_ = true;
                                                                } else {
                                                                    phi_1059_ = (_e4221_ == 0u);
                                                                }
                                                                let _e4227_ = phi_1059_;
                                                                phi_1065_ = bitcast<f32>(select(_e4220_, 0u, _e4227_));
                                                            }
                                                            let _e4231_ = phi_1065_;
                                                            phi_1066_ = _e4231_;
                                                        }
                                                        let _e4233_ = phi_1066_;
                                                        phi_1067_ = _e4233_;
                                                    }
                                                    let _e4243_ = phi_1067_;
                                                    switch bitcast<i32>(_e4212_) {
                                                        case 0: {
                                                            phi_1078_ = _e144_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_1078_ = _e144_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_1078_ = _e144_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_1078_ = _e144_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4250_ = phi_1078_;
                                                    let _e4251_ = bitcast<u32>(_e4250_);
                                                    let _e4252_ = (_e4251_ & 2139095040u);
                                                    let _e4253_ = (_e4252_ == 2139095040u);
                                                    if _e4253_ {
                                                        if ((_e4251_ & 2147483647u) > 2139095040u) {
                                                            phi_1144_ = 0.01f;
                                                        } else {
                                                            if ((_e4251_ & 2147483648u) == 0u) {
                                                                phi_1143_ = 8f;
                                                            } else {
                                                                phi_1143_ = 0.01f;
                                                            }
                                                            let _e4270_ = phi_1143_;
                                                            phi_1144_ = _e4270_;
                                                        }
                                                        let _e4272_ = phi_1144_;
                                                        phi_1203_ = _e4272_;
                                                    } else {
                                                        if (_e4250_ < 0.01f) {
                                                            phi_1202_ = 0.01f;
                                                        } else {
                                                            if (_e4250_ > 8f) {
                                                                phi_1201_ = 8f;
                                                            } else {
                                                                if _e4253_ {
                                                                    phi_1195_ = true;
                                                                } else {
                                                                    phi_1195_ = (_e4252_ == 0u);
                                                                }
                                                                let _e4258_ = phi_1195_;
                                                                phi_1201_ = bitcast<f32>(select(_e4251_, 0u, _e4258_));
                                                            }
                                                            let _e4262_ = phi_1201_;
                                                            phi_1202_ = _e4262_;
                                                        }
                                                        let _e4264_ = phi_1202_;
                                                        phi_1203_ = _e4264_;
                                                    }
                                                    let _e4274_ = phi_1203_;
                                                    let _e4277_ = (1f + (_e4243_ * (_e4243_ + _e4274_)));
                                                    let _e4280_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4277_)));
                                                    let _e4284_ = (_e4280_ + (_e4280_ * (1f - (_e4277_ * _e4280_))));
                                                    let _e4288_ = (_e4284_ + (_e4284_ * (1f - (_e4277_ * _e4284_))));
                                                    let _e4289_ = (_e4243_ * _e4288_);
                                                    let _e4290_ = (_e4243_ * _e4289_);
                                                    let _e4291_ = (_e4274_ + _e4274_);
                                                    if _e120_ {
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1234_ = _e4196_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1234_ = _e4196_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1234_ = _e4196_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1234_ = _e4196_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4838_ = phi_1234_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1245_ = _e4194_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1245_ = _e4194_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1245_ = _e4194_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1245_ = _e4194_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4845_ = phi_1245_;
                                                        let _e4846_ = array<f32, 2>(_e4838_, _e4845_);
                                                        let _e4847_ = (_e95_ & 255u);
                                                        let _e4848_ = (_e4289_ + _e4289_);
                                                        let _e4849_ = (_e4290_ + _e4290_);
                                                        let _e4851_ = ((_e4288_ + _e4288_) - 1f);
                                                        let _e4852_ = -(_e4848_);
                                                        let _e4853_ = (1f - _e4849_);
                                                        if _e299_ {
                                                            phi_1258_ = (_e4848_ * _e4208_);
                                                        } else {
                                                            phi_1258_ = 0f;
                                                        }
                                                        let _e4856_ = phi_1258_;
                                                        if _e299_ {
                                                            phi_1263_ = (_e4849_ * _e4208_);
                                                        } else {
                                                            phi_1263_ = 0f;
                                                        }
                                                        let _e4859_ = phi_1263_;
                                                        let _e4860_ = (_e4847_ == 0u);
                                                        if _e4860_ {
                                                            if (_e305_ > 0u) {
                                                                phi_1280_ = (_e4859_ + ((_e4848_ * _e4838_) + (_e4853_ * _e4845_)));
                                                                phi_1281_ = (_e4856_ + ((_e4851_ * _e4838_) + (_e4852_ * _e4845_)));
                                                            } else {
                                                                phi_1280_ = _e4859_;
                                                                phi_1281_ = _e4856_;
                                                            }
                                                            let _e4871_ = phi_1280_;
                                                            let _e4873_ = phi_1281_;
                                                            phi_1282_ = _e4871_;
                                                            phi_1283_ = _e4873_;
                                                        } else {
                                                            phi_1282_ = _e4859_;
                                                            phi_1283_ = _e4856_;
                                                        }
                                                        let _e4875_ = phi_1282_;
                                                        let _e4877_ = phi_1283_;
                                                        let _e4878_ = (_e4847_ < 1024u);
                                                        if _e4878_ {
                                                        } else {
                                                            phi_9630_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4847_] = _e4877_;
                                                        let _e4880_ = (256u + _e4847_);
                                                        let _e4881_ = (_e4880_ < 1024u);
                                                        if _e4881_ {
                                                        } else {
                                                            phi_9630_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4880_] = _e4875_;
                                                        workgroupBarrier();
                                                        phi_1298_ = _e4853_;
                                                        phi_1301_ = _e4848_;
                                                        phi_1303_ = _e4852_;
                                                        phi_1305_ = _e4851_;
                                                        phi_1307_ = 1u;
                                                        phi_1309_ = _e4875_;
                                                        phi_1311_ = _e4877_;
                                                        loop {
                                                            let _e4884_ = phi_1298_;
                                                            let _e4886_ = phi_1301_;
                                                            let _e4888_ = phi_1303_;
                                                            let _e4890_ = phi_1305_;
                                                            let _e4892_ = phi_1307_;
                                                            let _e4894_ = phi_1309_;
                                                            let _e4896_ = phi_1311_;
                                                            let _e4897_ = (_e4892_ < 256u);
                                                            if _e4897_ {
                                                                if (_e4847_ >= _e4892_) {
                                                                    let _e4900_ = ((_e4847_ - _e4892_) & 255u);
                                                                    if (_e4900_ < 1024u) {
                                                                    } else {
                                                                        phi_9620_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4903_ = scan_scratch[_e4900_];
                                                                    let _e4904_ = (256u + _e4900_);
                                                                    if (_e4904_ < 1024u) {
                                                                    } else {
                                                                        phi_9620_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4907_ = scan_scratch[_e4904_];
                                                                    phi_1348_ = (((_e4886_ * _e4903_) + (_e4884_ * _e4907_)) + _e4894_);
                                                                    phi_1349_ = (((_e4890_ * _e4903_) + (_e4888_ * _e4907_)) + _e4896_);
                                                                } else {
                                                                    phi_1348_ = _e4894_;
                                                                    phi_1349_ = _e4896_;
                                                                }
                                                                let _e4917_ = phi_1348_;
                                                                let _e4919_ = phi_1349_;
                                                                workgroupBarrier();
                                                                if _e4878_ {
                                                                } else {
                                                                    phi_9620_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4847_] = _e4919_;
                                                                if _e4881_ {
                                                                } else {
                                                                    phi_9620_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4880_] = _e4917_;
                                                                let _e4923_ = (_e4890_ + _e4884_);
                                                                workgroupBarrier();
                                                                phi_1299_ = ((_e4886_ * _e4888_) + (_e4884_ * _e4884_));
                                                                phi_1302_ = (_e4886_ * _e4923_);
                                                                phi_1304_ = (_e4888_ * _e4923_);
                                                                phi_1306_ = ((_e4890_ * _e4890_) + (_e4888_ * _e4886_));
                                                                phi_1308_ = (_e4892_ << bitcast<u32>(1i));
                                                                phi_1310_ = _e4917_;
                                                                phi_1312_ = _e4919_;
                                                            } else {
                                                                phi_1299_ = f32();
                                                                phi_1302_ = f32();
                                                                phi_1304_ = f32();
                                                                phi_1306_ = f32();
                                                                phi_1308_ = u32();
                                                                phi_1310_ = f32();
                                                                phi_1312_ = f32();
                                                            }
                                                            let _e4932_ = phi_1299_;
                                                            let _e4934_ = phi_1302_;
                                                            let _e4936_ = phi_1304_;
                                                            let _e4938_ = phi_1306_;
                                                            let _e4940_ = phi_1308_;
                                                            let _e4942_ = phi_1310_;
                                                            let _e4944_ = phi_1312_;
                                                            phi_1298_ = _e4932_;
                                                            phi_1301_ = _e4934_;
                                                            phi_1303_ = _e4936_;
                                                            phi_1305_ = _e4938_;
                                                            phi_1307_ = _e4940_;
                                                            phi_1309_ = _e4942_;
                                                            phi_1311_ = _e4944_;
                                                            phi_9620_ = _e4188_;
                                                            if !(_e4897_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e4947_ = phi_9620_;
                                                        phi_9630_ = _e4947_;
                                                        if _e4947_ {
                                                            break;
                                                        }
                                                        if _e4860_ {
                                                            phi_1398_ = _e4846_;
                                                        } else {
                                                            let _e4949_ = ((_e4847_ - 1u) & 255u);
                                                            if (_e4949_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4952_ = scan_scratch[_e4949_];
                                                            let _e4953_ = (256u + _e4949_);
                                                            if (_e4953_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4956_ = scan_scratch[_e4953_];
                                                            phi_1398_ = array<f32, 2>(_e4952_, _e4956_);
                                                        }
                                                        let _e4959_ = phi_1398_;
                                                        if (_e305_ > 0u) {
                                                            if (_e305_ <= 256u) {
                                                                phi_1408_ = (_e305_ - 1u);
                                                            } else {
                                                                phi_1408_ = 255u;
                                                            }
                                                            let _e4964_ = phi_1408_;
                                                            if (_e4964_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4967_ = scan_scratch[_e4964_];
                                                            let _e4968_ = bitcast<u32>(_e4967_);
                                                            let _e4969_ = (_e4968_ & 2139095040u);
                                                            if (_e4969_ == 2139095040u) {
                                                                phi_1426_ = true;
                                                            } else {
                                                                phi_1426_ = (_e4969_ == 0u);
                                                            }
                                                            let _e4973_ = phi_1426_;
                                                            let _e4976_ = (256u + _e4964_);
                                                            if (_e4976_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4979_ = scan_scratch[_e4976_];
                                                            let _e4980_ = bitcast<u32>(_e4979_);
                                                            let _e4981_ = (_e4980_ & 2139095040u);
                                                            if (_e4981_ == 2139095040u) {
                                                                phi_1450_ = true;
                                                            } else {
                                                                phi_1450_ = (_e4981_ == 0u);
                                                            }
                                                            let _e4985_ = phi_1450_;
                                                            phi_1457_ = array<f32, 2>(bitcast<f32>(select(_e4968_, 0u, _e4973_)), bitcast<f32>(select(_e4980_, 0u, _e4985_)));
                                                        } else {
                                                            phi_1457_ = _e4846_;
                                                        }
                                                        let _e4990_ = phi_1457_;
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1469_ = vec4<f32>(_e4990_[0], _e4196_.y, _e4196_.z, _e4196_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1469_ = vec4<f32>(_e4196_.x, _e4990_[0], _e4196_.z, _e4196_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1469_ = vec4<f32>(_e4196_.x, _e4196_.y, _e4990_[0], _e4196_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1469_ = vec4<f32>(_e4196_.x, _e4196_.y, _e4196_.z, _e4990_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e5014_ = phi_1469_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1481_ = vec4<f32>(_e4990_[1], _e4194_.y, _e4194_.z, _e4194_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1481_ = vec4<f32>(_e4194_.x, _e4990_[1], _e4194_.z, _e4194_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1481_ = vec4<f32>(_e4194_.x, _e4194_.y, _e4990_[1], _e4194_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1481_ = vec4<f32>(_e4194_.x, _e4194_.y, _e4194_.z, _e4990_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e5038_ = phi_1481_;
                                                        if _e299_ {
                                                            let _e5040_ = (_e4208_ - _e4959_[1]);
                                                            let _e5044_ = ((_e4288_ * _e4959_[0]) + (_e4289_ * _e5040_));
                                                            let _e5049_ = bitcast<u32>(((_e4959_[1] + (_e4289_ * _e4959_[0])) + (_e4290_ * _e5040_)));
                                                            let _e5050_ = (_e5049_ & 2139095040u);
                                                            if (_e5050_ == 2139095040u) {
                                                                phi_1507_ = true;
                                                            } else {
                                                                phi_1507_ = (_e5050_ == 0u);
                                                            }
                                                            let _e5054_ = phi_1507_;
                                                            let _e5056_ = bitcast<f32>(select(_e5049_, 0u, _e5054_));
                                                            switch bitcast<i32>(_e4212_) {
                                                                case 0: {
                                                                    phi_1523_ = vec4<f32>(_e5056_, _e4204_.y, _e4204_.z, _e4204_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_1523_ = vec4<f32>(_e4204_.x, _e5056_, _e4204_.z, _e4204_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_1523_ = vec4<f32>(_e4204_.x, _e4204_.y, _e5056_, _e4204_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_1523_ = vec4<f32>(_e4204_.x, _e4204_.y, _e4204_.z, _e5056_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e5079_ = phi_1523_;
                                                            let _e5080_ = bitcast<u32>(_e5044_);
                                                            let _e5081_ = (_e5080_ & 2139095040u);
                                                            if (_e5081_ == 2139095040u) {
                                                                phi_1534_ = true;
                                                            } else {
                                                                phi_1534_ = (_e5081_ == 0u);
                                                            }
                                                            let _e5085_ = phi_1534_;
                                                            let _e5087_ = bitcast<f32>(select(_e5080_, 0u, _e5085_));
                                                            switch bitcast<i32>(_e4212_) {
                                                                case 0: {
                                                                    phi_1550_ = vec4<f32>(_e5087_, _e4202_.y, _e4202_.z, _e4202_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_1550_ = vec4<f32>(_e4202_.x, _e5087_, _e4202_.z, _e4202_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_1550_ = vec4<f32>(_e4202_.x, _e4202_.y, _e5087_, _e4202_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_1550_ = vec4<f32>(_e4202_.x, _e4202_.y, _e4202_.z, _e5087_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e5110_ = phi_1550_;
                                                            let _e5113_ = bitcast<u32>((_e4208_ - (_e4291_ * _e5044_)));
                                                            let _e5114_ = (_e5113_ & 2139095040u);
                                                            if (_e5114_ == 2139095040u) {
                                                                phi_1563_ = true;
                                                            } else {
                                                                phi_1563_ = (_e5114_ == 0u);
                                                            }
                                                            let _e5118_ = phi_1563_;
                                                            phi_1569_ = _e5110_;
                                                            phi_1570_ = _e5079_;
                                                            phi_1571_ = bitcast<f32>(select(_e5113_, 0u, _e5118_));
                                                        } else {
                                                            phi_1569_ = _e4202_;
                                                            phi_1570_ = _e4204_;
                                                            phi_1571_ = _e4208_;
                                                        }
                                                        let _e5122_ = phi_1569_;
                                                        let _e5124_ = phi_1570_;
                                                        let _e5126_ = phi_1571_;
                                                        phi_9632_ = _e4947_;
                                                        phi_2202_ = _e4190_;
                                                        phi_2203_ = _e4192_;
                                                        phi_2204_ = _e5038_;
                                                        phi_2205_ = _e5014_;
                                                        phi_2206_ = _e4198_;
                                                        phi_2207_ = _e4200_;
                                                        phi_2208_ = _e5122_;
                                                        phi_2209_ = _e5124_;
                                                        phi_2210_ = _e4206_;
                                                        phi_2211_ = _e5126_;
                                                    } else {
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1582_ = _e4196_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1582_ = _e4196_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1582_ = _e4196_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1582_ = _e4196_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4298_ = phi_1582_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1593_ = _e4194_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1593_ = _e4194_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1593_ = _e4194_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1593_ = _e4194_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4305_ = phi_1593_;
                                                        let _e4306_ = array<f32, 2>(_e4298_, _e4305_);
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1605_ = _e4192_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1605_ = _e4192_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1605_ = _e4192_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1605_ = _e4192_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4313_ = phi_1605_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1616_ = _e4190_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1616_ = _e4190_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1616_ = _e4190_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1616_ = _e4190_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4320_ = phi_1616_;
                                                        let _e4321_ = array<f32, 2>(_e4313_, _e4320_);
                                                        let _e4322_ = (_e95_ & 255u);
                                                        let _e4323_ = (_e4289_ + _e4289_);
                                                        let _e4324_ = (_e4290_ + _e4290_);
                                                        let _e4326_ = ((_e4288_ + _e4288_) - 1f);
                                                        let _e4327_ = -(_e4323_);
                                                        let _e4328_ = (1f - _e4324_);
                                                        if _e299_ {
                                                            phi_1629_ = (_e4323_ * _e4208_);
                                                        } else {
                                                            phi_1629_ = 0f;
                                                        }
                                                        let _e4331_ = phi_1629_;
                                                        if _e299_ {
                                                            phi_1634_ = (_e4324_ * _e4208_);
                                                        } else {
                                                            phi_1634_ = 0f;
                                                        }
                                                        let _e4334_ = phi_1634_;
                                                        if _e299_ {
                                                            phi_1639_ = (_e4323_ * _e4206_);
                                                        } else {
                                                            phi_1639_ = 0f;
                                                        }
                                                        let _e4337_ = phi_1639_;
                                                        if _e299_ {
                                                            phi_1644_ = (_e4324_ * _e4206_);
                                                        } else {
                                                            phi_1644_ = 0f;
                                                        }
                                                        let _e4340_ = phi_1644_;
                                                        let _e4341_ = (_e4322_ == 0u);
                                                        if _e4341_ {
                                                            if (_e305_ > 0u) {
                                                                phi_1669_ = (_e4340_ + ((_e4323_ * _e4313_) + (_e4328_ * _e4320_)));
                                                                phi_1670_ = (_e4337_ + ((_e4326_ * _e4313_) + (_e4327_ * _e4320_)));
                                                                phi_1671_ = (_e4334_ + ((_e4323_ * _e4298_) + (_e4328_ * _e4305_)));
                                                                phi_1672_ = (_e4331_ + ((_e4326_ * _e4298_) + (_e4327_ * _e4305_)));
                                                            } else {
                                                                phi_1669_ = _e4340_;
                                                                phi_1670_ = _e4337_;
                                                                phi_1671_ = _e4334_;
                                                                phi_1672_ = _e4331_;
                                                            }
                                                            let _e4360_ = phi_1669_;
                                                            let _e4362_ = phi_1670_;
                                                            let _e4364_ = phi_1671_;
                                                            let _e4366_ = phi_1672_;
                                                            phi_1673_ = _e4360_;
                                                            phi_1674_ = _e4362_;
                                                            phi_1675_ = _e4364_;
                                                            phi_1676_ = _e4366_;
                                                        } else {
                                                            phi_1673_ = _e4340_;
                                                            phi_1674_ = _e4337_;
                                                            phi_1675_ = _e4334_;
                                                            phi_1676_ = _e4331_;
                                                        }
                                                        let _e4368_ = phi_1673_;
                                                        let _e4370_ = phi_1674_;
                                                        let _e4372_ = phi_1675_;
                                                        let _e4374_ = phi_1676_;
                                                        let _e4375_ = (_e4322_ < 1024u);
                                                        if _e4375_ {
                                                        } else {
                                                            phi_9630_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4322_] = _e4374_;
                                                        let _e4377_ = (256u + _e4322_);
                                                        let _e4378_ = (_e4377_ < 1024u);
                                                        if _e4378_ {
                                                        } else {
                                                            phi_9630_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4377_] = _e4372_;
                                                        let _e4380_ = (512u + _e4322_);
                                                        let _e4381_ = (_e4380_ < 1024u);
                                                        if _e4381_ {
                                                        } else {
                                                            phi_9630_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4380_] = _e4370_;
                                                        let _e4383_ = (768u + _e4322_);
                                                        let _e4384_ = (_e4383_ < 1024u);
                                                        if _e4384_ {
                                                        } else {
                                                            phi_9630_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4383_] = _e4368_;
                                                        workgroupBarrier();
                                                        phi_1705_ = _e4328_;
                                                        phi_1708_ = _e4323_;
                                                        phi_1710_ = _e4327_;
                                                        phi_1712_ = _e4326_;
                                                        phi_1714_ = 1u;
                                                        phi_1716_ = _e4368_;
                                                        phi_1718_ = _e4370_;
                                                        phi_1720_ = _e4372_;
                                                        phi_1722_ = _e4374_;
                                                        loop {
                                                            let _e4387_ = phi_1705_;
                                                            let _e4389_ = phi_1708_;
                                                            let _e4391_ = phi_1710_;
                                                            let _e4393_ = phi_1712_;
                                                            let _e4395_ = phi_1714_;
                                                            let _e4397_ = phi_1716_;
                                                            let _e4399_ = phi_1718_;
                                                            let _e4401_ = phi_1720_;
                                                            let _e4403_ = phi_1722_;
                                                            let _e4404_ = (_e4395_ < 256u);
                                                            if _e4404_ {
                                                                if (_e4322_ >= _e4395_) {
                                                                    let _e4407_ = ((_e4322_ - _e4395_) & 255u);
                                                                    if (_e4407_ < 1024u) {
                                                                    } else {
                                                                        phi_9559_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4410_ = scan_scratch[_e4407_];
                                                                    let _e4411_ = (256u + _e4407_);
                                                                    if (_e4411_ < 1024u) {
                                                                    } else {
                                                                        phi_9559_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4414_ = scan_scratch[_e4411_];
                                                                    let _e4415_ = (512u + _e4407_);
                                                                    if (_e4415_ < 1024u) {
                                                                    } else {
                                                                        phi_9559_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4418_ = scan_scratch[_e4415_];
                                                                    let _e4419_ = (768u + _e4407_);
                                                                    if (_e4419_ < 1024u) {
                                                                    } else {
                                                                        phi_9559_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4422_ = scan_scratch[_e4419_];
                                                                    phi_1783_ = (((_e4389_ * _e4418_) + (_e4387_ * _e4422_)) + _e4397_);
                                                                    phi_1784_ = (((_e4393_ * _e4418_) + (_e4391_ * _e4422_)) + _e4399_);
                                                                    phi_1785_ = (((_e4389_ * _e4410_) + (_e4387_ * _e4414_)) + _e4401_);
                                                                    phi_1786_ = (((_e4393_ * _e4410_) + (_e4391_ * _e4414_)) + _e4403_);
                                                                } else {
                                                                    phi_1783_ = _e4397_;
                                                                    phi_1784_ = _e4399_;
                                                                    phi_1785_ = _e4401_;
                                                                    phi_1786_ = _e4403_;
                                                                }
                                                                let _e4440_ = phi_1783_;
                                                                let _e4442_ = phi_1784_;
                                                                let _e4444_ = phi_1785_;
                                                                let _e4446_ = phi_1786_;
                                                                workgroupBarrier();
                                                                if _e4375_ {
                                                                } else {
                                                                    phi_9559_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4322_] = _e4446_;
                                                                if _e4378_ {
                                                                } else {
                                                                    phi_9559_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4377_] = _e4444_;
                                                                if _e4381_ {
                                                                } else {
                                                                    phi_9559_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4380_] = _e4442_;
                                                                if _e4384_ {
                                                                } else {
                                                                    phi_9559_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4383_] = _e4440_;
                                                                let _e4450_ = (_e4393_ + _e4387_);
                                                                workgroupBarrier();
                                                                phi_1706_ = ((_e4389_ * _e4391_) + (_e4387_ * _e4387_));
                                                                phi_1709_ = (_e4389_ * _e4450_);
                                                                phi_1711_ = (_e4391_ * _e4450_);
                                                                phi_1713_ = ((_e4393_ * _e4393_) + (_e4391_ * _e4389_));
                                                                phi_1715_ = (_e4395_ << bitcast<u32>(1i));
                                                                phi_1717_ = _e4440_;
                                                                phi_1719_ = _e4442_;
                                                                phi_1721_ = _e4444_;
                                                                phi_1723_ = _e4446_;
                                                            } else {
                                                                phi_1706_ = f32();
                                                                phi_1709_ = f32();
                                                                phi_1711_ = f32();
                                                                phi_1713_ = f32();
                                                                phi_1715_ = u32();
                                                                phi_1717_ = f32();
                                                                phi_1719_ = f32();
                                                                phi_1721_ = f32();
                                                                phi_1723_ = f32();
                                                            }
                                                            let _e4459_ = phi_1706_;
                                                            let _e4461_ = phi_1709_;
                                                            let _e4463_ = phi_1711_;
                                                            let _e4465_ = phi_1713_;
                                                            let _e4467_ = phi_1715_;
                                                            let _e4469_ = phi_1717_;
                                                            let _e4471_ = phi_1719_;
                                                            let _e4473_ = phi_1721_;
                                                            let _e4475_ = phi_1723_;
                                                            phi_1705_ = _e4459_;
                                                            phi_1708_ = _e4461_;
                                                            phi_1710_ = _e4463_;
                                                            phi_1712_ = _e4465_;
                                                            phi_1714_ = _e4467_;
                                                            phi_1716_ = _e4469_;
                                                            phi_1718_ = _e4471_;
                                                            phi_1720_ = _e4473_;
                                                            phi_1722_ = _e4475_;
                                                            phi_9559_ = _e4188_;
                                                            if !(_e4404_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e4478_ = phi_9559_;
                                                        phi_9630_ = _e4478_;
                                                        if _e4478_ {
                                                            break;
                                                        }
                                                        if _e4341_ {
                                                            phi_1866_ = _e4321_;
                                                            phi_1867_ = _e4306_;
                                                        } else {
                                                            let _e4480_ = ((_e4322_ - 1u) & 255u);
                                                            if (_e4480_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4483_ = scan_scratch[_e4480_];
                                                            let _e4484_ = (256u + _e4480_);
                                                            if (_e4484_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4487_ = scan_scratch[_e4484_];
                                                            let _e4489_ = (512u + _e4480_);
                                                            if (_e4489_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4492_ = scan_scratch[_e4489_];
                                                            let _e4493_ = (768u + _e4480_);
                                                            if (_e4493_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4496_ = scan_scratch[_e4493_];
                                                            phi_1866_ = array<f32, 2>(_e4492_, _e4496_);
                                                            phi_1867_ = array<f32, 2>(_e4483_, _e4487_);
                                                        }
                                                        let _e4499_ = phi_1866_;
                                                        let _e4501_ = phi_1867_;
                                                        if (_e305_ > 0u) {
                                                            if (_e305_ <= 256u) {
                                                                phi_1877_ = (_e305_ - 1u);
                                                            } else {
                                                                phi_1877_ = 255u;
                                                            }
                                                            let _e4506_ = phi_1877_;
                                                            if (_e4506_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4509_ = scan_scratch[_e4506_];
                                                            let _e4510_ = bitcast<u32>(_e4509_);
                                                            let _e4511_ = (_e4510_ & 2139095040u);
                                                            if (_e4511_ == 2139095040u) {
                                                                phi_1895_ = true;
                                                            } else {
                                                                phi_1895_ = (_e4511_ == 0u);
                                                            }
                                                            let _e4515_ = phi_1895_;
                                                            let _e4518_ = (256u + _e4506_);
                                                            if (_e4518_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4521_ = scan_scratch[_e4518_];
                                                            let _e4522_ = bitcast<u32>(_e4521_);
                                                            let _e4523_ = (_e4522_ & 2139095040u);
                                                            if (_e4523_ == 2139095040u) {
                                                                phi_1919_ = true;
                                                            } else {
                                                                phi_1919_ = (_e4523_ == 0u);
                                                            }
                                                            let _e4527_ = phi_1919_;
                                                            let _e4531_ = (512u + _e4506_);
                                                            if (_e4531_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4534_ = scan_scratch[_e4531_];
                                                            let _e4535_ = bitcast<u32>(_e4534_);
                                                            let _e4536_ = (_e4535_ & 2139095040u);
                                                            if (_e4536_ == 2139095040u) {
                                                                phi_1944_ = true;
                                                            } else {
                                                                phi_1944_ = (_e4536_ == 0u);
                                                            }
                                                            let _e4540_ = phi_1944_;
                                                            let _e4543_ = (768u + _e4506_);
                                                            if (_e4543_ < 1024u) {
                                                            } else {
                                                                phi_9630_ = true;
                                                                break;
                                                            }
                                                            let _e4546_ = scan_scratch[_e4543_];
                                                            let _e4547_ = bitcast<u32>(_e4546_);
                                                            let _e4548_ = (_e4547_ & 2139095040u);
                                                            if (_e4548_ == 2139095040u) {
                                                                phi_1968_ = true;
                                                            } else {
                                                                phi_1968_ = (_e4548_ == 0u);
                                                            }
                                                            let _e4552_ = phi_1968_;
                                                            phi_1975_ = array<f32, 2>(bitcast<f32>(select(_e4535_, 0u, _e4540_)), bitcast<f32>(select(_e4547_, 0u, _e4552_)));
                                                            phi_1976_ = array<f32, 2>(bitcast<f32>(select(_e4510_, 0u, _e4515_)), bitcast<f32>(select(_e4522_, 0u, _e4527_)));
                                                        } else {
                                                            phi_1975_ = _e4321_;
                                                            phi_1976_ = _e4306_;
                                                        }
                                                        let _e4557_ = phi_1975_;
                                                        let _e4559_ = phi_1976_;
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_1988_ = vec4<f32>(_e4559_[0], _e4196_.y, _e4196_.z, _e4196_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1988_ = vec4<f32>(_e4196_.x, _e4559_[0], _e4196_.z, _e4196_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1988_ = vec4<f32>(_e4196_.x, _e4196_.y, _e4559_[0], _e4196_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1988_ = vec4<f32>(_e4196_.x, _e4196_.y, _e4196_.z, _e4559_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4583_ = phi_1988_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_2000_ = vec4<f32>(_e4559_[1], _e4194_.y, _e4194_.z, _e4194_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2000_ = vec4<f32>(_e4194_.x, _e4559_[1], _e4194_.z, _e4194_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2000_ = vec4<f32>(_e4194_.x, _e4194_.y, _e4559_[1], _e4194_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2000_ = vec4<f32>(_e4194_.x, _e4194_.y, _e4194_.z, _e4559_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4607_ = phi_2000_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_2012_ = vec4<f32>(_e4557_[0], _e4192_.y, _e4192_.z, _e4192_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2012_ = vec4<f32>(_e4192_.x, _e4557_[0], _e4192_.z, _e4192_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2012_ = vec4<f32>(_e4192_.x, _e4192_.y, _e4557_[0], _e4192_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2012_ = vec4<f32>(_e4192_.x, _e4192_.y, _e4192_.z, _e4557_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4631_ = phi_2012_;
                                                        switch bitcast<i32>(_e4212_) {
                                                            case 0: {
                                                                phi_2024_ = vec4<f32>(_e4557_[1], _e4190_.y, _e4190_.z, _e4190_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2024_ = vec4<f32>(_e4190_.x, _e4557_[1], _e4190_.z, _e4190_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2024_ = vec4<f32>(_e4190_.x, _e4190_.y, _e4557_[1], _e4190_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2024_ = vec4<f32>(_e4190_.x, _e4190_.y, _e4190_.z, _e4557_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4655_ = phi_2024_;
                                                        if _e299_ {
                                                            let _e4657_ = (_e4208_ - _e4501_[1]);
                                                            let _e4661_ = ((_e4288_ * _e4501_[0]) + (_e4289_ * _e4657_));
                                                            let _e4666_ = bitcast<u32>(((_e4501_[1] + (_e4289_ * _e4501_[0])) + (_e4290_ * _e4657_)));
                                                            let _e4667_ = (_e4666_ & 2139095040u);
                                                            if (_e4667_ == 2139095040u) {
                                                                phi_2050_ = true;
                                                            } else {
                                                                phi_2050_ = (_e4667_ == 0u);
                                                            }
                                                            let _e4671_ = phi_2050_;
                                                            let _e4673_ = bitcast<f32>(select(_e4666_, 0u, _e4671_));
                                                            switch bitcast<i32>(_e4212_) {
                                                                case 0: {
                                                                    phi_2066_ = vec4<f32>(_e4673_, _e4204_.y, _e4204_.z, _e4204_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2066_ = vec4<f32>(_e4204_.x, _e4673_, _e4204_.z, _e4204_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2066_ = vec4<f32>(_e4204_.x, _e4204_.y, _e4673_, _e4204_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2066_ = vec4<f32>(_e4204_.x, _e4204_.y, _e4204_.z, _e4673_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4696_ = phi_2066_;
                                                            let _e4697_ = bitcast<u32>(_e4661_);
                                                            let _e4698_ = (_e4697_ & 2139095040u);
                                                            if (_e4698_ == 2139095040u) {
                                                                phi_2077_ = true;
                                                            } else {
                                                                phi_2077_ = (_e4698_ == 0u);
                                                            }
                                                            let _e4702_ = phi_2077_;
                                                            let _e4704_ = bitcast<f32>(select(_e4697_, 0u, _e4702_));
                                                            switch bitcast<i32>(_e4212_) {
                                                                case 0: {
                                                                    phi_2093_ = vec4<f32>(_e4704_, _e4202_.y, _e4202_.z, _e4202_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2093_ = vec4<f32>(_e4202_.x, _e4704_, _e4202_.z, _e4202_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2093_ = vec4<f32>(_e4202_.x, _e4202_.y, _e4704_, _e4202_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2093_ = vec4<f32>(_e4202_.x, _e4202_.y, _e4202_.z, _e4704_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4727_ = phi_2093_;
                                                            let _e4730_ = bitcast<u32>((_e4208_ - (_e4291_ * _e4661_)));
                                                            let _e4731_ = (_e4730_ & 2139095040u);
                                                            if (_e4731_ == 2139095040u) {
                                                                phi_2106_ = true;
                                                            } else {
                                                                phi_2106_ = (_e4731_ == 0u);
                                                            }
                                                            let _e4735_ = phi_2106_;
                                                            let _e4739_ = (_e4206_ - _e4499_[1]);
                                                            let _e4743_ = ((_e4288_ * _e4499_[0]) + (_e4289_ * _e4739_));
                                                            let _e4748_ = bitcast<u32>(((_e4499_[1] + (_e4289_ * _e4499_[0])) + (_e4290_ * _e4739_)));
                                                            let _e4749_ = (_e4748_ & 2139095040u);
                                                            if (_e4749_ == 2139095040u) {
                                                                phi_2134_ = true;
                                                            } else {
                                                                phi_2134_ = (_e4749_ == 0u);
                                                            }
                                                            let _e4753_ = phi_2134_;
                                                            let _e4755_ = bitcast<f32>(select(_e4748_, 0u, _e4753_));
                                                            switch bitcast<i32>(_e4212_) {
                                                                case 0: {
                                                                    phi_2150_ = vec4<f32>(_e4755_, _e4200_.y, _e4200_.z, _e4200_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2150_ = vec4<f32>(_e4200_.x, _e4755_, _e4200_.z, _e4200_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2150_ = vec4<f32>(_e4200_.x, _e4200_.y, _e4755_, _e4200_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2150_ = vec4<f32>(_e4200_.x, _e4200_.y, _e4200_.z, _e4755_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4778_ = phi_2150_;
                                                            let _e4779_ = bitcast<u32>(_e4743_);
                                                            let _e4780_ = (_e4779_ & 2139095040u);
                                                            if (_e4780_ == 2139095040u) {
                                                                phi_2161_ = true;
                                                            } else {
                                                                phi_2161_ = (_e4780_ == 0u);
                                                            }
                                                            let _e4784_ = phi_2161_;
                                                            let _e4786_ = bitcast<f32>(select(_e4779_, 0u, _e4784_));
                                                            switch bitcast<i32>(_e4212_) {
                                                                case 0: {
                                                                    phi_2177_ = vec4<f32>(_e4786_, _e4198_.y, _e4198_.z, _e4198_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2177_ = vec4<f32>(_e4198_.x, _e4786_, _e4198_.z, _e4198_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2177_ = vec4<f32>(_e4198_.x, _e4198_.y, _e4786_, _e4198_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2177_ = vec4<f32>(_e4198_.x, _e4198_.y, _e4198_.z, _e4786_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4809_ = phi_2177_;
                                                            let _e4812_ = bitcast<u32>((_e4206_ - (_e4291_ * _e4743_)));
                                                            let _e4813_ = (_e4812_ & 2139095040u);
                                                            if (_e4813_ == 2139095040u) {
                                                                phi_2190_ = true;
                                                            } else {
                                                                phi_2190_ = (_e4813_ == 0u);
                                                            }
                                                            let _e4817_ = phi_2190_;
                                                            phi_2196_ = _e4809_;
                                                            phi_2197_ = _e4778_;
                                                            phi_2198_ = _e4727_;
                                                            phi_2199_ = _e4696_;
                                                            phi_2200_ = bitcast<f32>(select(_e4812_, 0u, _e4817_));
                                                            phi_2201_ = bitcast<f32>(select(_e4730_, 0u, _e4735_));
                                                        } else {
                                                            phi_2196_ = _e4198_;
                                                            phi_2197_ = _e4200_;
                                                            phi_2198_ = _e4202_;
                                                            phi_2199_ = _e4204_;
                                                            phi_2200_ = _e4206_;
                                                            phi_2201_ = _e4208_;
                                                        }
                                                        let _e4821_ = phi_2196_;
                                                        let _e4823_ = phi_2197_;
                                                        let _e4825_ = phi_2198_;
                                                        let _e4827_ = phi_2199_;
                                                        let _e4829_ = phi_2200_;
                                                        let _e4831_ = phi_2201_;
                                                        phi_9632_ = _e4478_;
                                                        phi_2202_ = _e4655_;
                                                        phi_2203_ = _e4631_;
                                                        phi_2204_ = _e4607_;
                                                        phi_2205_ = _e4583_;
                                                        phi_2206_ = _e4821_;
                                                        phi_2207_ = _e4823_;
                                                        phi_2208_ = _e4825_;
                                                        phi_2209_ = _e4827_;
                                                        phi_2210_ = _e4829_;
                                                        phi_2211_ = _e4831_;
                                                    }
                                                    let _e5128_ = phi_9632_;
                                                    let _e5130_ = phi_2202_;
                                                    let _e5132_ = phi_2203_;
                                                    let _e5134_ = phi_2204_;
                                                    let _e5136_ = phi_2205_;
                                                    let _e5138_ = phi_2206_;
                                                    let _e5140_ = phi_2207_;
                                                    let _e5142_ = phi_2208_;
                                                    let _e5144_ = phi_2209_;
                                                    let _e5146_ = phi_2210_;
                                                    let _e5148_ = phi_2211_;
                                                    phi_9631_ = _e5128_;
                                                    phi_904_ = _e5130_;
                                                    phi_907_ = _e5132_;
                                                    phi_909_ = _e5134_;
                                                    phi_911_ = _e5136_;
                                                    phi_913_ = _e5138_;
                                                    phi_915_ = _e5140_;
                                                    phi_917_ = _e5142_;
                                                    phi_919_ = _e5144_;
                                                    phi_921_ = _e5146_;
                                                    phi_923_ = _e5148_;
                                                    phi_925_ = (_e4210_ + 1u);
                                                } else {
                                                    phi_9631_ = _e4188_;
                                                    phi_904_ = vec4<f32>();
                                                    phi_907_ = vec4<f32>();
                                                    phi_909_ = vec4<f32>();
                                                    phi_911_ = vec4<f32>();
                                                    phi_913_ = vec4<f32>();
                                                    phi_915_ = vec4<f32>();
                                                    phi_917_ = vec4<f32>();
                                                    phi_919_ = vec4<f32>();
                                                    phi_921_ = f32();
                                                    phi_923_ = f32();
                                                    phi_925_ = u32();
                                                }
                                                let _e5151_ = phi_9631_;
                                                let _e5153_ = phi_904_;
                                                let _e5155_ = phi_907_;
                                                let _e5157_ = phi_909_;
                                                let _e5159_ = phi_911_;
                                                let _e5161_ = phi_913_;
                                                let _e5163_ = phi_915_;
                                                let _e5165_ = phi_917_;
                                                let _e5167_ = phi_919_;
                                                let _e5169_ = phi_921_;
                                                let _e5171_ = phi_923_;
                                                let _e5173_ = phi_925_;
                                                phi_9583_ = _e5151_;
                                                phi_903_ = _e5153_;
                                                phi_906_ = _e5155_;
                                                phi_908_ = _e5157_;
                                                phi_910_ = _e5159_;
                                                phi_912_ = _e5161_;
                                                phi_914_ = _e5163_;
                                                phi_916_ = _e5165_;
                                                phi_918_ = _e5167_;
                                                phi_920_ = _e5169_;
                                                phi_922_ = _e5171_;
                                                phi_924_ = _e5173_;
                                                phi_9630_ = _e5151_;
                                                if !(_e4211_) {
                                                    break;
                                                }
                                            }
                                            let _e5176_ = phi_9630_;
                                            phi_9683_ = _e5176_;
                                            if _e5176_ {
                                                break;
                                            }
                                            if _e299_ {
                                                let _e5177_ = (_e482_ * _e130_);
                                                let _e5178_ = (_e5177_ < _e91_);
                                                if _e5178_ {
                                                    if _e5178_ {
                                                    } else {
                                                        phi_9683_ = true;
                                                        break;
                                                    }
                                                    let _e5182_ = local_28_;
                                                    outputs.member[_e5177_] = _e5182_;
                                                }
                                                let _e5183_ = (_e5177_ + 1u);
                                                let _e5184_ = (_e5183_ < _e91_);
                                                if _e5184_ {
                                                    if _e5184_ {
                                                    } else {
                                                        phi_9683_ = true;
                                                        break;
                                                    }
                                                    let _e5188_ = local_29_;
                                                    outputs.member[_e5183_] = _e5188_;
                                                }
                                                if _e120_ {
                                                } else {
                                                    let _e5189_ = (_e5177_ + 2u);
                                                    let _e5190_ = (_e5189_ < _e91_);
                                                    if _e5190_ {
                                                        if _e5190_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e5194_ = local_30_;
                                                        outputs.member[_e5189_] = _e5194_;
                                                    }
                                                    let _e5195_ = (_e5177_ + 3u);
                                                    let _e5196_ = (_e5195_ < _e91_);
                                                    if _e5196_ {
                                                        if _e5196_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e5200_ = local_31_;
                                                        outputs.member[_e5195_] = _e5200_;
                                                    }
                                                }
                                                let _e5202_ = local_32_;
                                                let _e5204_ = local_33_;
                                                let _e5206_ = (_e482_ < _e93_);
                                                if _e5206_ {
                                                    if _e5206_ {
                                                    } else {
                                                        phi_9683_ = true;
                                                        break;
                                                    }
                                                    aux_outputs.member[_e482_] = vec4<f32>(_e5202_, _e5204_, 0f, 0f);
                                                }
                                            }
                                            phi_9685_ = _e5176_;
                                            let _e6130_ = local_50_;
                                            phi_8639_ = _e6130_;
                                            let _e6135_ = local_52_;
                                            phi_8640_ = _e6135_;
                                            let _e6140_ = local_54_;
                                            phi_8641_ = _e6140_;
                                            let _e6145_ = local_56_;
                                            phi_8642_ = _e6145_;
                                        } else {
                                            if _e299_ {
                                                if (_e127_ == 0u) {
                                                    let _e577_ = ((_e80_.z * _e106_) + _e298_);
                                                    let _e578_ = (_e577_ < _e83_);
                                                    if _e578_ {
                                                        if _e578_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e581_ = inputs.member[_e577_];
                                                        phi_2298_ = _e581_;
                                                    } else {
                                                        phi_2298_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e583_ = phi_2298_;
                                                    let _e586_ = bitcast<u32>(_e583_.x);
                                                    let _e587_ = (_e586_ & 2139095040u);
                                                    if (_e587_ == 2139095040u) {
                                                        phi_2311_ = true;
                                                    } else {
                                                        phi_2311_ = (_e587_ == 0u);
                                                    }
                                                    let _e591_ = phi_2311_;
                                                    let _e593_ = bitcast<f32>(select(_e586_, 0u, _e591_));
                                                    if _e120_ {
                                                        let _e705_ = bitcast<u32>((_e229_.x * _e593_));
                                                        let _e706_ = (_e705_ & 2139095040u);
                                                        if (_e706_ == 2139095040u) {
                                                            phi_2338_ = true;
                                                        } else {
                                                            phi_2338_ = (_e706_ == 0u);
                                                        }
                                                        let _e710_ = phi_2338_;
                                                        let _e713_ = bitcast<u32>((_e229_.y * _e593_));
                                                        let _e714_ = (_e713_ & 2139095040u);
                                                        if (_e714_ == 2139095040u) {
                                                            phi_2354_ = true;
                                                        } else {
                                                            phi_2354_ = (_e714_ == 0u);
                                                        }
                                                        let _e718_ = phi_2354_;
                                                        let _e721_ = bitcast<u32>((_e229_.z * _e593_));
                                                        let _e722_ = (_e721_ & 2139095040u);
                                                        if (_e722_ == 2139095040u) {
                                                            phi_2370_ = true;
                                                        } else {
                                                            phi_2370_ = (_e722_ == 0u);
                                                        }
                                                        let _e726_ = phi_2370_;
                                                        let _e729_ = bitcast<u32>((_e229_.w * _e593_));
                                                        let _e730_ = (_e729_ & 2139095040u);
                                                        if (_e730_ == 2139095040u) {
                                                            phi_2386_ = true;
                                                        } else {
                                                            phi_2386_ = (_e730_ == 0u);
                                                        }
                                                        let _e734_ = phi_2386_;
                                                        let _e737_ = vec4<f32>(bitcast<f32>(select(_e705_, 0u, _e710_)), bitcast<f32>(select(_e713_, 0u, _e718_)), bitcast<f32>(select(_e721_, 0u, _e726_)), bitcast<f32>(select(_e729_, 0u, _e734_)));
                                                        phi_2577_ = type_20_(_e737_, _e737_);
                                                    } else {
                                                        let _e594_ = bitcast<u32>(_e583_.y);
                                                        let _e595_ = (_e594_ & 2139095040u);
                                                        if (_e595_ == 2139095040u) {
                                                            phi_2404_ = true;
                                                        } else {
                                                            phi_2404_ = (_e595_ == 0u);
                                                        }
                                                        let _e599_ = phi_2404_;
                                                        let _e601_ = bitcast<f32>(select(_e594_, 0u, _e599_));
                                                        let _e603_ = (0.5f * (_e593_ + _e601_));
                                                        let _e605_ = (0.5f * (_e593_ - _e601_));
                                                        let _e607_ = (_e229_.x * _e603_);
                                                        let _e609_ = (_e229_.y * _e603_);
                                                        let _e611_ = (_e229_.z * _e603_);
                                                        let _e613_ = (_e229_.w * _e603_);
                                                        let _e615_ = (_e236_.x * _e605_);
                                                        let _e617_ = (_e236_.y * _e605_);
                                                        let _e619_ = (_e236_.z * _e605_);
                                                        let _e621_ = (_e236_.w * _e605_);
                                                        let _e626_ = bitcast<u32>((_e607_ + _e615_));
                                                        let _e627_ = (_e626_ & 2139095040u);
                                                        if (_e627_ == 2139095040u) {
                                                            phi_2444_ = true;
                                                        } else {
                                                            phi_2444_ = (_e627_ == 0u);
                                                        }
                                                        let _e631_ = phi_2444_;
                                                        let _e634_ = bitcast<u32>((_e609_ + _e617_));
                                                        let _e635_ = (_e634_ & 2139095040u);
                                                        if (_e635_ == 2139095040u) {
                                                            phi_2460_ = true;
                                                        } else {
                                                            phi_2460_ = (_e635_ == 0u);
                                                        }
                                                        let _e639_ = phi_2460_;
                                                        let _e642_ = bitcast<u32>((_e611_ + _e619_));
                                                        let _e643_ = (_e642_ & 2139095040u);
                                                        if (_e643_ == 2139095040u) {
                                                            phi_2476_ = true;
                                                        } else {
                                                            phi_2476_ = (_e643_ == 0u);
                                                        }
                                                        let _e647_ = phi_2476_;
                                                        let _e650_ = bitcast<u32>((_e613_ + _e621_));
                                                        let _e651_ = (_e650_ & 2139095040u);
                                                        if (_e651_ == 2139095040u) {
                                                            phi_2492_ = true;
                                                        } else {
                                                            phi_2492_ = (_e651_ == 0u);
                                                        }
                                                        let _e655_ = phi_2492_;
                                                        let _e663_ = bitcast<u32>((_e607_ - _e615_));
                                                        let _e664_ = (_e663_ & 2139095040u);
                                                        if (_e664_ == 2139095040u) {
                                                            phi_2521_ = true;
                                                        } else {
                                                            phi_2521_ = (_e664_ == 0u);
                                                        }
                                                        let _e668_ = phi_2521_;
                                                        let _e671_ = bitcast<u32>((_e609_ - _e617_));
                                                        let _e672_ = (_e671_ & 2139095040u);
                                                        if (_e672_ == 2139095040u) {
                                                            phi_2537_ = true;
                                                        } else {
                                                            phi_2537_ = (_e672_ == 0u);
                                                        }
                                                        let _e676_ = phi_2537_;
                                                        let _e679_ = bitcast<u32>((_e611_ - _e619_));
                                                        let _e680_ = (_e679_ & 2139095040u);
                                                        if (_e680_ == 2139095040u) {
                                                            phi_2553_ = true;
                                                        } else {
                                                            phi_2553_ = (_e680_ == 0u);
                                                        }
                                                        let _e684_ = phi_2553_;
                                                        let _e687_ = bitcast<u32>((_e613_ - _e621_));
                                                        let _e688_ = (_e687_ & 2139095040u);
                                                        if (_e688_ == 2139095040u) {
                                                            phi_2569_ = true;
                                                        } else {
                                                            phi_2569_ = (_e688_ == 0u);
                                                        }
                                                        let _e692_ = phi_2569_;
                                                        phi_2577_ = type_20_(vec4<f32>(bitcast<f32>(select(_e626_, 0u, _e631_)), bitcast<f32>(select(_e634_, 0u, _e639_)), bitcast<f32>(select(_e642_, 0u, _e647_)), bitcast<f32>(select(_e650_, 0u, _e655_))), vec4<f32>(bitcast<f32>(select(_e663_, 0u, _e668_)), bitcast<f32>(select(_e671_, 0u, _e676_)), bitcast<f32>(select(_e679_, 0u, _e684_)), bitcast<f32>(select(_e687_, 0u, _e692_))));
                                                    }
                                                    let _e740_ = phi_2577_;
                                                    phi_2747_ = _e740_;
                                                } else {
                                                    let _e485_ = (_e482_ * _e128_);
                                                    let _e486_ = (_e485_ < _e83_);
                                                    if _e486_ {
                                                        if _e486_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e489_ = inputs.member[_e485_];
                                                        phi_2590_ = _e489_;
                                                    } else {
                                                        phi_2590_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e491_ = phi_2590_;
                                                    let _e493_ = bitcast<u32>(_e491_.x);
                                                    let _e494_ = (_e493_ & 2139095040u);
                                                    if (_e494_ == 2139095040u) {
                                                        phi_2602_ = true;
                                                    } else {
                                                        phi_2602_ = (_e494_ == 0u);
                                                    }
                                                    let _e498_ = phi_2602_;
                                                    let _e502_ = bitcast<u32>(_e491_.y);
                                                    let _e503_ = (_e502_ & 2139095040u);
                                                    if (_e503_ == 2139095040u) {
                                                        phi_2619_ = true;
                                                    } else {
                                                        phi_2619_ = (_e503_ == 0u);
                                                    }
                                                    let _e507_ = phi_2619_;
                                                    let _e511_ = bitcast<u32>(_e491_.z);
                                                    let _e512_ = (_e511_ & 2139095040u);
                                                    if (_e512_ == 2139095040u) {
                                                        phi_2636_ = true;
                                                    } else {
                                                        phi_2636_ = (_e512_ == 0u);
                                                    }
                                                    let _e516_ = phi_2636_;
                                                    let _e520_ = bitcast<u32>(_e491_.w);
                                                    let _e521_ = (_e520_ & 2139095040u);
                                                    if (_e521_ == 2139095040u) {
                                                        phi_2653_ = true;
                                                    } else {
                                                        phi_2653_ = (_e521_ == 0u);
                                                    }
                                                    let _e525_ = phi_2653_;
                                                    if _e120_ {
                                                        phi_2745_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    } else {
                                                        let _e529_ = (_e485_ + 1u);
                                                        let _e530_ = (_e529_ < _e83_);
                                                        if _e530_ {
                                                            if _e530_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e533_ = inputs.member[_e529_];
                                                            phi_2675_ = _e533_;
                                                        } else {
                                                            phi_2675_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e535_ = phi_2675_;
                                                        let _e537_ = bitcast<u32>(_e535_.x);
                                                        let _e538_ = (_e537_ & 2139095040u);
                                                        if (_e538_ == 2139095040u) {
                                                            phi_2687_ = true;
                                                        } else {
                                                            phi_2687_ = (_e538_ == 0u);
                                                        }
                                                        let _e542_ = phi_2687_;
                                                        let _e546_ = bitcast<u32>(_e535_.y);
                                                        let _e547_ = (_e546_ & 2139095040u);
                                                        if (_e547_ == 2139095040u) {
                                                            phi_2704_ = true;
                                                        } else {
                                                            phi_2704_ = (_e547_ == 0u);
                                                        }
                                                        let _e551_ = phi_2704_;
                                                        let _e555_ = bitcast<u32>(_e535_.z);
                                                        let _e556_ = (_e555_ & 2139095040u);
                                                        if (_e556_ == 2139095040u) {
                                                            phi_2721_ = true;
                                                        } else {
                                                            phi_2721_ = (_e556_ == 0u);
                                                        }
                                                        let _e560_ = phi_2721_;
                                                        let _e564_ = bitcast<u32>(_e535_.w);
                                                        let _e565_ = (_e564_ & 2139095040u);
                                                        if (_e565_ == 2139095040u) {
                                                            phi_2738_ = true;
                                                        } else {
                                                            phi_2738_ = (_e565_ == 0u);
                                                        }
                                                        let _e569_ = phi_2738_;
                                                        phi_2745_ = vec4<f32>(bitcast<f32>(select(_e537_, 0u, _e542_)), bitcast<f32>(select(_e546_, 0u, _e551_)), bitcast<f32>(select(_e555_, 0u, _e560_)), bitcast<f32>(select(_e564_, 0u, _e569_)));
                                                    }
                                                    let _e574_ = phi_2745_;
                                                    phi_2747_ = type_20_(vec4<f32>(bitcast<f32>(select(_e493_, 0u, _e498_)), bitcast<f32>(select(_e502_, 0u, _e507_)), bitcast<f32>(select(_e511_, 0u, _e516_)), bitcast<f32>(select(_e520_, 0u, _e525_))), _e574_);
                                                }
                                                let _e742_ = phi_2747_;
                                                phi_2749_ = _e742_;
                                            } else {
                                                phi_2749_ = type_20_(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            }
                                            let _e744_ = phi_2749_;
                                            if _e299_ {
                                                if _e124_ {
                                                    let _e747_ = (_e482_ * _e130_);
                                                    if _e120_ {
                                                        let _e775_ = (_e747_ < _e85_);
                                                        if _e775_ {
                                                            if _e775_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e778_ = mod_inputs.member[_e747_];
                                                            phi_2773_ = _e778_;
                                                        } else {
                                                            phi_2773_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e780_ = phi_2773_;
                                                        let _e781_ = (_e747_ + 1u);
                                                        let _e782_ = (_e781_ < _e85_);
                                                        if _e782_ {
                                                            if _e782_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e785_ = mod_inputs.member[_e781_];
                                                            phi_2786_ = _e785_;
                                                        } else {
                                                            phi_2786_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e787_ = phi_2786_;
                                                        phi_2838_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        phi_2839_ = _e787_;
                                                        phi_2840_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        phi_2841_ = _e780_;
                                                    } else {
                                                        let _e748_ = (_e747_ < _e85_);
                                                        if _e748_ {
                                                            if _e748_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e751_ = mod_inputs.member[_e747_];
                                                            phi_2798_ = _e751_;
                                                        } else {
                                                            phi_2798_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e753_ = phi_2798_;
                                                        let _e754_ = (_e747_ + 1u);
                                                        let _e755_ = (_e754_ < _e85_);
                                                        if _e755_ {
                                                            if _e755_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e758_ = mod_inputs.member[_e754_];
                                                            phi_2811_ = _e758_;
                                                        } else {
                                                            phi_2811_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e760_ = phi_2811_;
                                                        let _e761_ = (_e747_ + 2u);
                                                        let _e762_ = (_e761_ < _e85_);
                                                        if _e762_ {
                                                            if _e762_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e765_ = mod_inputs.member[_e761_];
                                                            phi_2824_ = _e765_;
                                                        } else {
                                                            phi_2824_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e767_ = phi_2824_;
                                                        let _e768_ = (_e747_ + 3u);
                                                        let _e769_ = (_e768_ < _e85_);
                                                        if _e769_ {
                                                            if _e769_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e772_ = mod_inputs.member[_e768_];
                                                            phi_2837_ = _e772_;
                                                        } else {
                                                            phi_2837_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e774_ = phi_2837_;
                                                        phi_2838_ = _e774_;
                                                        phi_2839_ = _e767_;
                                                        phi_2840_ = _e760_;
                                                        phi_2841_ = _e753_;
                                                    }
                                                    let _e789_ = phi_2838_;
                                                    let _e791_ = phi_2839_;
                                                    let _e793_ = phi_2840_;
                                                    let _e795_ = phi_2841_;
                                                    phi_2842_ = _e789_;
                                                    phi_2843_ = _e791_;
                                                    phi_2844_ = _e793_;
                                                    phi_2845_ = _e795_;
                                                } else {
                                                    phi_2842_ = vec4<f32>();
                                                    phi_2843_ = vec4<f32>();
                                                    phi_2844_ = vec4<f32>();
                                                    phi_2845_ = vec4<f32>();
                                                }
                                                let _e797_ = phi_2842_;
                                                let _e799_ = phi_2843_;
                                                let _e801_ = phi_2844_;
                                                let _e803_ = phi_2845_;
                                                phi_2847_ = _e797_;
                                                phi_2848_ = _e799_;
                                                phi_2849_ = _e801_;
                                                phi_2850_ = _e803_;
                                                phi_2851_ = select(true, false, _e124_);
                                            } else {
                                                phi_2847_ = vec4<f32>();
                                                phi_2848_ = vec4<f32>();
                                                phi_2849_ = vec4<f32>();
                                                phi_2850_ = vec4<f32>();
                                                phi_2851_ = true;
                                            }
                                            let _e806_ = phi_2847_;
                                            let _e808_ = phi_2848_;
                                            let _e810_ = phi_2849_;
                                            let _e812_ = phi_2850_;
                                            let _e814_ = phi_2851_;
                                            let _e815_ = vec4(_e814_);
                                            let _e816_ = select(_e806_, vec4<f32>(0f, 0f, 0f, 0f), _e815_);
                                            let _e817_ = select(_e808_, vec4<f32>(0f, 0f, 0f, 0f), _e815_);
                                            let _e818_ = select(_e810_, vec4<f32>(0f, 0f, 0f, 0f), _e815_);
                                            let _e819_ = select(_e812_, vec4<f32>(0f, 0f, 0f, 0f), _e815_);
                                            phi_9092_ = _e285_;
                                            phi_2860_ = _e287_;
                                            phi_2863_ = _e289_;
                                            phi_2865_ = _e291_;
                                            phi_2867_ = _e293_;
                                            phi_2869_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2871_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2873_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2875_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2877_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2879_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2881_ = 0u;
                                            loop {
                                                let _e821_ = phi_9092_;
                                                let _e823_ = phi_2860_;
                                                let _e825_ = phi_2863_;
                                                let _e827_ = phi_2865_;
                                                let _e829_ = phi_2867_;
                                                let _e831_ = phi_2869_;
                                                let _e833_ = phi_2871_;
                                                let _e835_ = phi_2873_;
                                                let _e837_ = phi_2875_;
                                                let _e839_ = phi_2877_;
                                                let _e841_ = phi_2879_;
                                                let _e843_ = phi_2881_;
                                                local = _e841_;
                                                local_1_ = _e841_;
                                                local_2_ = _e841_;
                                                local_3_ = _e841_;
                                                local_4_ = _e839_;
                                                local_5_ = _e839_;
                                                local_6_ = _e839_;
                                                local_7_ = _e839_;
                                                local_8_ = _e835_;
                                                local_9_ = _e835_;
                                                local_10_ = _e835_;
                                                local_11_ = _e835_;
                                                local_12_ = _e833_;
                                                local_13_ = _e833_;
                                                local_14_ = _e833_;
                                                local_15_ = _e833_;
                                                local_16_ = _e841_;
                                                local_17_ = _e839_;
                                                local_18_ = _e837_;
                                                local_19_ = _e835_;
                                                local_20_ = _e833_;
                                                local_21_ = _e831_;
                                                local_22_ = _e841_;
                                                local_23_ = _e839_;
                                                local_24_ = _e837_;
                                                local_25_ = _e835_;
                                                local_26_ = _e833_;
                                                local_27_ = _e831_;
                                                local_51_ = _e823_;
                                                local_53_ = _e825_;
                                                local_55_ = _e827_;
                                                local_57_ = _e829_;
                                                let _e844_ = (_e843_ < 4u);
                                                if _e844_ {
                                                    let _e845_ = (_e843_ & 3u);
                                                    switch bitcast<i32>(_e845_) {
                                                        case 0: {
                                                            phi_2899_ = _e137_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_2899_ = _e137_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_2899_ = _e137_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_2899_ = _e137_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e852_ = phi_2899_;
                                                    let _e853_ = bitcast<u32>(_e852_);
                                                    let _e854_ = (_e853_ & 2139095040u);
                                                    let _e855_ = (_e854_ == 2139095040u);
                                                    if _e855_ {
                                                        if ((_e853_ & 2147483647u) > 2139095040u) {
                                                            phi_2965_ = 0.00001f;
                                                        } else {
                                                            if ((_e853_ & 2147483648u) == 0u) {
                                                                phi_2964_ = 64f;
                                                            } else {
                                                                phi_2964_ = 0.00001f;
                                                            }
                                                            let _e872_ = phi_2964_;
                                                            phi_2965_ = _e872_;
                                                        }
                                                        let _e874_ = phi_2965_;
                                                        phi_3024_ = _e874_;
                                                    } else {
                                                        if (_e852_ < 0.00001f) {
                                                            phi_3023_ = 0.00001f;
                                                        } else {
                                                            if (_e852_ > 64f) {
                                                                phi_3022_ = 64f;
                                                            } else {
                                                                if _e855_ {
                                                                    phi_3016_ = true;
                                                                } else {
                                                                    phi_3016_ = (_e854_ == 0u);
                                                                }
                                                                let _e860_ = phi_3016_;
                                                                phi_3022_ = bitcast<f32>(select(_e853_, 0u, _e860_));
                                                            }
                                                            let _e864_ = phi_3022_;
                                                            phi_3023_ = _e864_;
                                                        }
                                                        let _e866_ = phi_3023_;
                                                        phi_3024_ = _e866_;
                                                    }
                                                    let _e876_ = phi_3024_;
                                                    switch bitcast<i32>(_e845_) {
                                                        case 0: {
                                                            phi_3035_ = _e144_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3035_ = _e144_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3035_ = _e144_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3035_ = _e144_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e883_ = phi_3035_;
                                                    let _e884_ = bitcast<u32>(_e883_);
                                                    let _e885_ = (_e884_ & 2139095040u);
                                                    let _e886_ = (_e885_ == 2139095040u);
                                                    if _e886_ {
                                                        if ((_e884_ & 2147483647u) > 2139095040u) {
                                                            phi_3101_ = 0f;
                                                        } else {
                                                            if ((_e884_ & 2147483648u) == 0u) {
                                                                phi_3100_ = 8f;
                                                            } else {
                                                                phi_3100_ = 0f;
                                                            }
                                                            let _e903_ = phi_3100_;
                                                            phi_3101_ = _e903_;
                                                        }
                                                        let _e905_ = phi_3101_;
                                                        phi_3160_ = _e905_;
                                                    } else {
                                                        if (_e883_ < 0f) {
                                                            phi_3159_ = 0f;
                                                        } else {
                                                            if (_e883_ > 8f) {
                                                                phi_3158_ = 8f;
                                                            } else {
                                                                if _e886_ {
                                                                    phi_3152_ = true;
                                                                } else {
                                                                    phi_3152_ = (_e885_ == 0u);
                                                                }
                                                                let _e891_ = phi_3152_;
                                                                phi_3158_ = bitcast<f32>(select(_e884_, 0u, _e891_));
                                                            }
                                                            let _e895_ = phi_3158_;
                                                            phi_3159_ = _e895_;
                                                        }
                                                        let _e897_ = phi_3159_;
                                                        phi_3160_ = _e897_;
                                                    }
                                                    let _e907_ = phi_3160_;
                                                    switch bitcast<i32>(_e845_) {
                                                        case 0: {
                                                            phi_3171_ = _e151_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3171_ = _e151_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3171_ = _e151_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3171_ = _e151_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e914_ = phi_3171_;
                                                    let _e915_ = bitcast<u32>(_e914_);
                                                    let _e916_ = (_e915_ & 2139095040u);
                                                    let _e917_ = (_e916_ == 2139095040u);
                                                    if _e917_ {
                                                        if ((_e915_ & 2147483647u) > 2139095040u) {
                                                            phi_3238_ = 0f;
                                                        } else {
                                                            if ((_e915_ & 2147483648u) == 0u) {
                                                                phi_3237_ = 5f;
                                                            } else {
                                                                phi_3237_ = -5f;
                                                            }
                                                            let _e934_ = phi_3237_;
                                                            phi_3238_ = _e934_;
                                                        }
                                                        let _e936_ = phi_3238_;
                                                        phi_3297_ = _e936_;
                                                    } else {
                                                        if (_e914_ < -5f) {
                                                            phi_3296_ = -5f;
                                                        } else {
                                                            if (_e914_ > 5f) {
                                                                phi_3295_ = 5f;
                                                            } else {
                                                                if _e917_ {
                                                                    phi_3289_ = true;
                                                                } else {
                                                                    phi_3289_ = (_e916_ == 0u);
                                                                }
                                                                let _e922_ = phi_3289_;
                                                                phi_3295_ = bitcast<f32>(select(_e915_, 0u, _e922_));
                                                            }
                                                            let _e926_ = phi_3295_;
                                                            phi_3296_ = _e926_;
                                                        }
                                                        let _e928_ = phi_3296_;
                                                        phi_3297_ = _e928_;
                                                    }
                                                    let _e938_ = phi_3297_;
                                                    switch bitcast<i32>(_e845_) {
                                                        case 0: {
                                                            phi_3308_ = _e158_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3308_ = _e158_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3308_ = _e158_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3308_ = _e158_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e945_ = phi_3308_;
                                                    let _e946_ = bitcast<u32>(_e945_);
                                                    let _e947_ = (_e946_ & 2139095040u);
                                                    let _e948_ = (_e947_ == 2139095040u);
                                                    if _e948_ {
                                                        if ((_e946_ & 2147483647u) > 2139095040u) {
                                                            phi_3375_ = 0f;
                                                        } else {
                                                            if ((_e946_ & 2147483648u) == 0u) {
                                                                phi_3374_ = 5f;
                                                            } else {
                                                                phi_3374_ = -5f;
                                                            }
                                                            let _e965_ = phi_3374_;
                                                            phi_3375_ = _e965_;
                                                        }
                                                        let _e967_ = phi_3375_;
                                                        phi_3434_ = _e967_;
                                                    } else {
                                                        if (_e945_ < -5f) {
                                                            phi_3433_ = -5f;
                                                        } else {
                                                            if (_e945_ > 5f) {
                                                                phi_3432_ = 5f;
                                                            } else {
                                                                if _e948_ {
                                                                    phi_3426_ = true;
                                                                } else {
                                                                    phi_3426_ = (_e947_ == 0u);
                                                                }
                                                                let _e953_ = phi_3426_;
                                                                phi_3432_ = bitcast<f32>(select(_e946_, 0u, _e953_));
                                                            }
                                                            let _e957_ = phi_3432_;
                                                            phi_3433_ = _e957_;
                                                        }
                                                        let _e959_ = phi_3433_;
                                                        phi_3434_ = _e959_;
                                                    }
                                                    let _e969_ = phi_3434_;
                                                    switch bitcast<i32>(_e845_) {
                                                        case 0: {
                                                            phi_3445_ = _e165_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3445_ = _e165_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3445_ = _e165_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3445_ = _e165_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e976_ = phi_3445_;
                                                    let _e977_ = bitcast<u32>(_e976_);
                                                    let _e978_ = (_e977_ & 2139095040u);
                                                    let _e979_ = (_e978_ == 2139095040u);
                                                    if _e979_ {
                                                        if ((_e977_ & 2147483647u) > 2139095040u) {
                                                            phi_3511_ = 0f;
                                                        } else {
                                                            if ((_e977_ & 2147483648u) == 0u) {
                                                                phi_3510_ = 16f;
                                                            } else {
                                                                phi_3510_ = 0f;
                                                            }
                                                            let _e996_ = phi_3510_;
                                                            phi_3511_ = _e996_;
                                                        }
                                                        let _e998_ = phi_3511_;
                                                        phi_3570_ = _e998_;
                                                    } else {
                                                        if (_e976_ < 0f) {
                                                            phi_3569_ = 0f;
                                                        } else {
                                                            if (_e976_ > 16f) {
                                                                phi_3568_ = 16f;
                                                            } else {
                                                                if _e979_ {
                                                                    phi_3562_ = true;
                                                                } else {
                                                                    phi_3562_ = (_e978_ == 0u);
                                                                }
                                                                let _e984_ = phi_3562_;
                                                                phi_3568_ = bitcast<f32>(select(_e977_, 0u, _e984_));
                                                            }
                                                            let _e988_ = phi_3568_;
                                                            phi_3569_ = _e988_;
                                                        }
                                                        let _e990_ = phi_3569_;
                                                        phi_3570_ = _e990_;
                                                    }
                                                    let _e1000_ = phi_3570_;
                                                    if _e299_ {
                                                        switch bitcast<i32>(_e845_) {
                                                            case 0: {
                                                                phi_3584_ = _e744_.member.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3584_ = _e744_.member.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3584_ = _e744_.member.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3584_ = _e744_.member.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1007_ = phi_3584_;
                                                        let _e1008_ = bitcast<u32>(_e1007_);
                                                        let _e1009_ = (_e1008_ & 2139095040u);
                                                        if (_e1009_ == 2139095040u) {
                                                            phi_3595_ = true;
                                                        } else {
                                                            phi_3595_ = (_e1009_ == 0u);
                                                        }
                                                        let _e1013_ = phi_3595_;
                                                        phi_3601_ = bitcast<f32>(select(_e1008_, 0u, _e1013_));
                                                    } else {
                                                        phi_3601_ = 0f;
                                                    }
                                                    let _e1017_ = phi_3601_;
                                                    if _e299_ {
                                                        if _e120_ {
                                                            phi_3635_ = f32();
                                                        } else {
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_3618_ = _e744_.member_1_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3618_ = _e744_.member_1_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3618_ = _e744_.member_1_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3618_ = _e744_.member_1_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1024_ = phi_3618_;
                                                            let _e1025_ = bitcast<u32>(_e1024_);
                                                            let _e1026_ = (_e1025_ & 2139095040u);
                                                            if (_e1026_ == 2139095040u) {
                                                                phi_3629_ = true;
                                                            } else {
                                                                phi_3629_ = (_e1026_ == 0u);
                                                            }
                                                            let _e1030_ = phi_3629_;
                                                            phi_3635_ = bitcast<f32>(select(_e1025_, 0u, _e1030_));
                                                        }
                                                        let _e1034_ = phi_3635_;
                                                        phi_3636_ = _e1034_;
                                                    } else {
                                                        phi_3636_ = f32();
                                                    }
                                                    let _e1036_ = phi_3636_;
                                                    let _e1038_ = select(_e1036_, 0f, select(true, _e120_, _e299_));
                                                    if _e124_ {
                                                        if (_e938_ == 0f) {
                                                            let _e1040_ = (_e969_ == 0f);
                                                            if _e1040_ {
                                                                phi_3654_ = (_e1000_ == 0f);
                                                            } else {
                                                                phi_3654_ = bool();
                                                            }
                                                            let _e1043_ = phi_3654_;
                                                            phi_3656_ = _e1043_;
                                                            phi_3657_ = select(true, false, _e1040_);
                                                        } else {
                                                            phi_3656_ = bool();
                                                            phi_3657_ = true;
                                                        }
                                                        let _e1046_ = phi_3656_;
                                                        let _e1048_ = phi_3657_;
                                                        let _e1049_ = select(_e1046_, false, _e1048_);
                                                        if _e1049_ {
                                                            phi_9467_ = _e821_;
                                                            phi_6347_ = vec4<f32>();
                                                            phi_6348_ = vec4<f32>();
                                                            phi_6349_ = vec4<f32>();
                                                            phi_6350_ = vec4<f32>();
                                                            phi_6351_ = vec4<f32>();
                                                            phi_6352_ = vec4<f32>();
                                                            phi_6353_ = vec4<f32>();
                                                            phi_6354_ = vec4<f32>();
                                                            phi_6355_ = vec4<f32>();
                                                            phi_6356_ = vec4<f32>();
                                                        } else {
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_3675_ = _e819_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3675_ = _e819_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3675_ = _e819_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3675_ = _e819_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1056_ = phi_3675_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_3686_ = _e817_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3686_ = _e817_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3686_ = _e817_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3686_ = _e817_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1063_ = phi_3686_;
                                                            let _e1064_ = bitcast<u32>(_e1056_);
                                                            let _e1065_ = (_e1064_ & 2139095040u);
                                                            let _e1066_ = (_e1065_ == 2139095040u);
                                                            if _e1066_ {
                                                                if ((_e1064_ & 2147483647u) > 2139095040u) {
                                                                    phi_3753_ = 0f;
                                                                } else {
                                                                    if ((_e1064_ & 2147483648u) == 0u) {
                                                                        phi_3752_ = 64f;
                                                                    } else {
                                                                        phi_3752_ = -64f;
                                                                    }
                                                                    let _e1083_ = phi_3752_;
                                                                    phi_3753_ = _e1083_;
                                                                }
                                                                let _e1085_ = phi_3753_;
                                                                phi_3812_ = _e1085_;
                                                            } else {
                                                                if (_e1056_ < -64f) {
                                                                    phi_3811_ = -64f;
                                                                } else {
                                                                    if (_e1056_ > 64f) {
                                                                        phi_3810_ = 64f;
                                                                    } else {
                                                                        if _e1066_ {
                                                                            phi_3804_ = true;
                                                                        } else {
                                                                            phi_3804_ = (_e1065_ == 0u);
                                                                        }
                                                                        let _e1071_ = phi_3804_;
                                                                        phi_3810_ = bitcast<f32>(select(_e1064_, 0u, _e1071_));
                                                                    }
                                                                    let _e1075_ = phi_3810_;
                                                                    phi_3811_ = _e1075_;
                                                                }
                                                                let _e1077_ = phi_3811_;
                                                                phi_3812_ = _e1077_;
                                                            }
                                                            let _e1087_ = phi_3812_;
                                                            let _e1088_ = bitcast<u32>(_e1063_);
                                                            let _e1089_ = (_e1088_ & 2139095040u);
                                                            let _e1090_ = (_e1089_ == 2139095040u);
                                                            if _e1090_ {
                                                                if ((_e1088_ & 2147483647u) > 2139095040u) {
                                                                    phi_3879_ = 0f;
                                                                } else {
                                                                    if ((_e1088_ & 2147483648u) == 0u) {
                                                                        phi_3878_ = 64f;
                                                                    } else {
                                                                        phi_3878_ = -64f;
                                                                    }
                                                                    let _e1107_ = phi_3878_;
                                                                    phi_3879_ = _e1107_;
                                                                }
                                                                let _e1109_ = phi_3879_;
                                                                phi_3938_ = _e1109_;
                                                            } else {
                                                                if (_e1063_ < -64f) {
                                                                    phi_3937_ = -64f;
                                                                } else {
                                                                    if (_e1063_ > 64f) {
                                                                        phi_3936_ = 64f;
                                                                    } else {
                                                                        if _e1090_ {
                                                                            phi_3930_ = true;
                                                                        } else {
                                                                            phi_3930_ = (_e1089_ == 0u);
                                                                        }
                                                                        let _e1095_ = phi_3930_;
                                                                        phi_3936_ = bitcast<f32>(select(_e1088_, 0u, _e1095_));
                                                                    }
                                                                    let _e1099_ = phi_3936_;
                                                                    phi_3937_ = _e1099_;
                                                                }
                                                                let _e1101_ = phi_3937_;
                                                                phi_3938_ = _e1101_;
                                                            }
                                                            let _e1111_ = phi_3938_;
                                                            let _e1114_ = ((_e938_ * _e1087_) + (_e969_ * _e1111_));
                                                            let _e1116_ = select(-5f, _e1114_, (_e1114_ >= -5f));
                                                            let _e1118_ = select(5f, _e1116_, (_e1116_ <= 5f));
                                                            let _e1120_ = (_e1118_ - _e1118_);
                                                            let _e1137_ = (_e876_ * (bitcast<f32>(((bitcast<u32>((_e1118_ + 12582912f)) + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1120_)) * _e1120_)) * _e1120_)) * _e1120_)) * _e1120_))));
                                                            let _e1138_ = bitcast<u32>(_e1137_);
                                                            let _e1139_ = (_e1138_ & 2139095040u);
                                                            let _e1140_ = (_e1139_ == 2139095040u);
                                                            if _e1140_ {
                                                                if ((_e1138_ & 2147483647u) > 2139095040u) {
                                                                    phi_4044_ = 0.00001f;
                                                                } else {
                                                                    if ((_e1138_ & 2147483648u) == 0u) {
                                                                        phi_4043_ = 64f;
                                                                    } else {
                                                                        phi_4043_ = 0.00001f;
                                                                    }
                                                                    let _e1157_ = phi_4043_;
                                                                    phi_4044_ = _e1157_;
                                                                }
                                                                let _e1159_ = phi_4044_;
                                                                phi_4103_ = _e1159_;
                                                            } else {
                                                                if (_e1137_ < 0.00001f) {
                                                                    phi_4102_ = 0.00001f;
                                                                } else {
                                                                    if (_e1137_ > 64f) {
                                                                        phi_4101_ = 64f;
                                                                    } else {
                                                                        if _e1140_ {
                                                                            phi_4095_ = true;
                                                                        } else {
                                                                            phi_4095_ = (_e1139_ == 0u);
                                                                        }
                                                                        let _e1145_ = phi_4095_;
                                                                        phi_4101_ = bitcast<f32>(select(_e1138_, 0u, _e1145_));
                                                                    }
                                                                    let _e1149_ = phi_4101_;
                                                                    phi_4102_ = _e1149_;
                                                                }
                                                                let _e1151_ = phi_4102_;
                                                                phi_4103_ = _e1151_;
                                                            }
                                                            let _e1161_ = phi_4103_;
                                                            let _e1165_ = (_e907_ + (_e1000_ * select(0f, _e1087_, (_e1087_ > 0f))));
                                                            let _e1166_ = bitcast<u32>(_e1165_);
                                                            let _e1167_ = (_e1166_ & 2139095040u);
                                                            let _e1168_ = (_e1167_ == 2139095040u);
                                                            if _e1168_ {
                                                                if ((_e1166_ & 2147483647u) > 2139095040u) {
                                                                    phi_4180_ = 0f;
                                                                } else {
                                                                    if ((_e1166_ & 2147483648u) == 0u) {
                                                                        phi_4179_ = 64f;
                                                                    } else {
                                                                        phi_4179_ = 0f;
                                                                    }
                                                                    let _e1185_ = phi_4179_;
                                                                    phi_4180_ = _e1185_;
                                                                }
                                                                let _e1187_ = phi_4180_;
                                                                phi_4239_ = _e1187_;
                                                            } else {
                                                                if (_e1165_ < 0f) {
                                                                    phi_4238_ = 0f;
                                                                } else {
                                                                    if (_e1165_ > 64f) {
                                                                        phi_4237_ = 64f;
                                                                    } else {
                                                                        if _e1168_ {
                                                                            phi_4231_ = true;
                                                                        } else {
                                                                            phi_4231_ = (_e1167_ == 0u);
                                                                        }
                                                                        let _e1173_ = phi_4231_;
                                                                        phi_4237_ = bitcast<f32>(select(_e1166_, 0u, _e1173_));
                                                                    }
                                                                    let _e1177_ = phi_4237_;
                                                                    phi_4238_ = _e1177_;
                                                                }
                                                                let _e1179_ = phi_4238_;
                                                                phi_4239_ = _e1179_;
                                                            }
                                                            let _e1189_ = phi_4239_;
                                                            let _e1192_ = (1f + (_e1161_ * (_e1161_ + _e1189_)));
                                                            let _e1195_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1192_)));
                                                            let _e1199_ = (_e1195_ + (_e1195_ * (1f - (_e1192_ * _e1195_))));
                                                            let _e1203_ = (_e1199_ + (_e1199_ * (1f - (_e1192_ * _e1199_))));
                                                            let _e1204_ = (_e1161_ * _e1203_);
                                                            let _e1205_ = (_e1161_ * _e1204_);
                                                            if _e299_ {
                                                                let _e1206_ = (_e1204_ + _e1204_);
                                                                let _e1207_ = (_e1205_ + _e1205_);
                                                                phi_4269_ = type_16_(((_e1203_ + _e1203_) - 1f), -(_e1206_), _e1206_, (1f - _e1207_), (_e1206_ * _e1017_), (_e1207_ * _e1017_));
                                                            } else {
                                                                phi_4269_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e1216_ = phi_4269_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_4280_ = _e829_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4280_ = _e829_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4280_ = _e829_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4280_ = _e829_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1223_ = phi_4280_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_4291_ = _e827_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4291_ = _e827_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4291_ = _e827_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4291_ = _e827_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1230_ = phi_4291_;
                                                            let _e1232_ = (_e95_ & 255u);
                                                            let _e1234_ = (_e1232_ >> bitcast<u32>(1i));
                                                            let _e1236_ = ((_e1232_ & 1u) != 0u);
                                                            if _e1236_ {
                                                            } else {
                                                                let _e1237_ = (_e1234_ & 127u);
                                                                if (_e1237_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1237_] = _e1216_.member;
                                                                let _e1242_ = (128u + _e1237_);
                                                                if (_e1242_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1242_] = _e1216_.member_1_;
                                                                let _e1246_ = (256u + _e1237_);
                                                                if (_e1246_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1246_] = _e1216_.member_2_;
                                                                let _e1250_ = (384u + _e1237_);
                                                                if (_e1250_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1250_] = _e1216_.member_3_;
                                                                let _e1254_ = (512u + _e1237_);
                                                                if (_e1254_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1254_] = _e1216_.member_4_;
                                                                let _e1258_ = (640u + _e1237_);
                                                                if (_e1258_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1258_] = _e1216_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e1236_ {
                                                                let _e1261_ = (_e1234_ & 127u);
                                                                if (_e1261_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1264_ = scan_scratch[_e1261_];
                                                                let _e1265_ = (128u + _e1261_);
                                                                if (_e1265_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1268_ = scan_scratch[_e1265_];
                                                                let _e1269_ = (256u + _e1261_);
                                                                if (_e1269_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1272_ = scan_scratch[_e1269_];
                                                                let _e1273_ = (384u + _e1261_);
                                                                if (_e1273_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1276_ = scan_scratch[_e1273_];
                                                                let _e1277_ = (512u + _e1261_);
                                                                if (_e1277_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1280_ = scan_scratch[_e1277_];
                                                                let _e1281_ = (640u + _e1261_);
                                                                if (_e1281_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1284_ = scan_scratch[_e1281_];
                                                                phi_4437_ = type_16_(((_e1216_.member * _e1264_) + (_e1216_.member_1_ * _e1272_)), ((_e1216_.member * _e1268_) + (_e1216_.member_1_ * _e1276_)), ((_e1216_.member_2_ * _e1264_) + (_e1216_.member_3_ * _e1272_)), ((_e1216_.member_2_ * _e1268_) + (_e1216_.member_3_ * _e1276_)), (((_e1216_.member * _e1280_) + (_e1216_.member_1_ * _e1284_)) + _e1216_.member_4_), (((_e1216_.member_2_ * _e1280_) + (_e1216_.member_3_ * _e1284_)) + _e1216_.member_5_));
                                                                phi_4438_ = type_16_(_e1264_, _e1268_, _e1272_, _e1276_, _e1280_, _e1284_);
                                                            } else {
                                                                phi_4437_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                phi_4438_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e1314_ = phi_4437_;
                                                            let _e1316_ = phi_4438_;
                                                            workgroupBarrier();
                                                            if _e1236_ {
                                                                let _e1317_ = (_e1234_ & 127u);
                                                                if (_e1317_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1317_] = _e1314_.member;
                                                                let _e1322_ = (128u + _e1317_);
                                                                if (_e1322_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1322_] = _e1314_.member_1_;
                                                                let _e1326_ = (256u + _e1317_);
                                                                if (_e1326_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1326_] = _e1314_.member_2_;
                                                                let _e1330_ = (384u + _e1317_);
                                                                if (_e1330_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1330_] = _e1314_.member_3_;
                                                                let _e1334_ = (512u + _e1317_);
                                                                if (_e1334_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1334_] = _e1314_.member_4_;
                                                                let _e1338_ = (640u + _e1317_);
                                                                if (_e1338_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1338_] = _e1314_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            let _e1341_ = (_e1232_ < 128u);
                                                            if _e1341_ {
                                                                let _e1342_ = (_e1232_ & 127u);
                                                                if (_e1342_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1345_ = scan_scratch[_e1342_];
                                                                let _e1346_ = (128u + _e1342_);
                                                                if (_e1346_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1349_ = scan_scratch[_e1346_];
                                                                let _e1350_ = (256u + _e1342_);
                                                                if (_e1350_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1353_ = scan_scratch[_e1350_];
                                                                let _e1354_ = (384u + _e1342_);
                                                                if (_e1354_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1357_ = scan_scratch[_e1354_];
                                                                let _e1358_ = (512u + _e1342_);
                                                                if (_e1358_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1361_ = scan_scratch[_e1358_];
                                                                let _e1362_ = (640u + _e1342_);
                                                                if (_e1362_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1365_ = scan_scratch[_e1362_];
                                                                phi_4544_ = type_16_(_e1345_, _e1349_, _e1353_, _e1357_, _e1361_, _e1365_);
                                                            } else {
                                                                phi_4544_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e1368_ = phi_4544_;
                                                            phi_4546_ = 1u;
                                                            phi_4549_ = _e1368_;
                                                            loop {
                                                                let _e1370_ = phi_4546_;
                                                                let _e1372_ = phi_4549_;
                                                                let _e1373_ = (_e1370_ < 128u);
                                                                if _e1373_ {
                                                                    if _e1341_ {
                                                                        let _e1374_ = (_e1232_ >= _e1370_);
                                                                        if _e1374_ {
                                                                            let _e1376_ = ((_e1232_ - _e1370_) & 127u);
                                                                            if (_e1376_ < 1024u) {
                                                                            } else {
                                                                                phi_9022_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1379_ = scan_scratch[_e1376_];
                                                                            let _e1380_ = (128u + _e1376_);
                                                                            if (_e1380_ < 1024u) {
                                                                            } else {
                                                                                phi_9022_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1383_ = scan_scratch[_e1380_];
                                                                            let _e1384_ = (256u + _e1376_);
                                                                            if (_e1384_ < 1024u) {
                                                                            } else {
                                                                                phi_9022_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1387_ = scan_scratch[_e1384_];
                                                                            let _e1388_ = (384u + _e1376_);
                                                                            if (_e1388_ < 1024u) {
                                                                            } else {
                                                                                phi_9022_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1391_ = scan_scratch[_e1388_];
                                                                            let _e1392_ = (512u + _e1376_);
                                                                            if (_e1392_ < 1024u) {
                                                                            } else {
                                                                                phi_9022_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1395_ = scan_scratch[_e1392_];
                                                                            let _e1396_ = (640u + _e1376_);
                                                                            if (_e1396_ < 1024u) {
                                                                            } else {
                                                                                phi_9022_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1399_ = scan_scratch[_e1396_];
                                                                            phi_4649_ = type_16_(((_e1372_.member * _e1379_) + (_e1372_.member_1_ * _e1387_)), ((_e1372_.member * _e1383_) + (_e1372_.member_1_ * _e1391_)), ((_e1372_.member_2_ * _e1379_) + (_e1372_.member_3_ * _e1387_)), ((_e1372_.member_2_ * _e1383_) + (_e1372_.member_3_ * _e1391_)), (((_e1372_.member * _e1395_) + (_e1372_.member_1_ * _e1399_)) + _e1372_.member_4_), (((_e1372_.member_2_ * _e1395_) + (_e1372_.member_3_ * _e1399_)) + _e1372_.member_5_));
                                                                        } else {
                                                                            phi_4649_ = type_16_();
                                                                        }
                                                                        let _e1428_ = phi_4649_;
                                                                        phi_4651_ = _e1428_;
                                                                        phi_4652_ = select(true, false, _e1374_);
                                                                    } else {
                                                                        phi_4651_ = type_16_();
                                                                        phi_4652_ = true;
                                                                    }
                                                                    let _e1431_ = phi_4651_;
                                                                    let _e1433_ = phi_4652_;
                                                                    if _e1433_ {
                                                                        phi_4656_ = _e1372_;
                                                                    } else {
                                                                        phi_4656_ = _e1431_;
                                                                    }
                                                                    let _e1435_ = phi_4656_;
                                                                    workgroupBarrier();
                                                                    if _e1341_ {
                                                                        let _e1436_ = (_e1232_ & 127u);
                                                                        if (_e1436_ < 1024u) {
                                                                        } else {
                                                                            phi_9022_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1436_] = _e1435_.member;
                                                                        let _e1441_ = (128u + _e1436_);
                                                                        if (_e1441_ < 1024u) {
                                                                        } else {
                                                                            phi_9022_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1441_] = _e1435_.member_1_;
                                                                        let _e1445_ = (256u + _e1436_);
                                                                        if (_e1445_ < 1024u) {
                                                                        } else {
                                                                            phi_9022_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1445_] = _e1435_.member_2_;
                                                                        let _e1449_ = (384u + _e1436_);
                                                                        if (_e1449_ < 1024u) {
                                                                        } else {
                                                                            phi_9022_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1449_] = _e1435_.member_3_;
                                                                        let _e1453_ = (512u + _e1436_);
                                                                        if (_e1453_ < 1024u) {
                                                                        } else {
                                                                            phi_9022_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1453_] = _e1435_.member_4_;
                                                                        let _e1457_ = (640u + _e1436_);
                                                                        if (_e1457_ < 1024u) {
                                                                        } else {
                                                                            phi_9022_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1457_] = _e1435_.member_5_;
                                                                        phi_4709_ = _e1435_;
                                                                    } else {
                                                                        phi_4709_ = _e1372_;
                                                                    }
                                                                    let _e1461_ = phi_4709_;
                                                                    workgroupBarrier();
                                                                    phi_4547_ = (_e1370_ << bitcast<u32>(1i));
                                                                    phi_4550_ = _e1461_;
                                                                } else {
                                                                    phi_4547_ = u32();
                                                                    phi_4550_ = type_16_();
                                                                }
                                                                let _e1465_ = phi_4547_;
                                                                let _e1467_ = phi_4550_;
                                                                phi_4546_ = _e1465_;
                                                                phi_4549_ = _e1467_;
                                                                phi_9022_ = _e821_;
                                                                if !(_e1373_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e1470_ = phi_9022_;
                                                            phi_9502_ = _e1470_;
                                                            if _e1470_ {
                                                                break;
                                                            }
                                                            let _e1471_ = (_e1234_ == 0u);
                                                            if _e1471_ {
                                                                phi_4773_ = array<f32, 2>(_e1223_, _e1230_);
                                                            } else {
                                                                let _e1473_ = ((_e1234_ - 1u) & 127u);
                                                                if (_e1473_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1476_ = scan_scratch[_e1473_];
                                                                let _e1477_ = (128u + _e1473_);
                                                                if (_e1477_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1480_ = scan_scratch[_e1477_];
                                                                let _e1481_ = (256u + _e1473_);
                                                                if (_e1481_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1484_ = scan_scratch[_e1481_];
                                                                let _e1485_ = (384u + _e1473_);
                                                                if (_e1485_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1488_ = scan_scratch[_e1485_];
                                                                let _e1489_ = (512u + _e1473_);
                                                                if (_e1489_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1492_ = scan_scratch[_e1489_];
                                                                let _e1493_ = (640u + _e1473_);
                                                                if (_e1493_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e1496_ = scan_scratch[_e1493_];
                                                                phi_4773_ = array<f32, 2>((((_e1476_ * _e1223_) + (_e1480_ * _e1230_)) + _e1492_), (((_e1484_ * _e1223_) + (_e1488_ * _e1230_)) + _e1496_));
                                                            }
                                                            let _e1507_ = phi_4773_;
                                                            if _e1236_ {
                                                                phi_4796_ = array<f32, 2>((((_e1316_.member * _e1507_[0]) + (_e1316_.member_1_ * _e1507_[1])) + _e1316_.member_4_), (((_e1316_.member_2_ * _e1507_[0]) + (_e1316_.member_3_ * _e1507_[1])) + _e1316_.member_5_));
                                                            } else {
                                                                phi_4796_ = _e1507_;
                                                            }
                                                            let _e1526_ = phi_4796_;
                                                            workgroupBarrier();
                                                            let _e1527_ = (_e305_ == 0u);
                                                            if _e1527_ {
                                                                phi_4807_ = 0u;
                                                            } else {
                                                                if (_e305_ <= 256u) {
                                                                    phi_4806_ = (_e305_ - 1u);
                                                                } else {
                                                                    phi_4806_ = 255u;
                                                                }
                                                                let _e1531_ = phi_4806_;
                                                                phi_4807_ = _e1531_;
                                                            }
                                                            let _e1533_ = phi_4807_;
                                                            if _e1527_ {
                                                                if (_e1232_ == 0u) {
                                                                    scan_scratch[0] = _e1223_;
                                                                    scan_scratch[1] = _e1230_;
                                                                }
                                                            } else {
                                                                if (_e1232_ == _e1533_) {
                                                                    let _e1551_ = bitcast<u32>((((_e1216_.member * _e1526_[0]) + (_e1216_.member_1_ * _e1526_[1])) + _e1216_.member_4_));
                                                                    let _e1552_ = (_e1551_ & 2139095040u);
                                                                    if (_e1552_ == 2139095040u) {
                                                                        phi_4850_ = true;
                                                                    } else {
                                                                        phi_4850_ = (_e1552_ == 0u);
                                                                    }
                                                                    let _e1556_ = phi_4850_;
                                                                    scan_scratch[0] = bitcast<f32>(select(_e1551_, 0u, _e1556_));
                                                                    let _e1560_ = bitcast<u32>((((_e1216_.member_2_ * _e1526_[0]) + (_e1216_.member_3_ * _e1526_[1])) + _e1216_.member_5_));
                                                                    let _e1561_ = (_e1560_ & 2139095040u);
                                                                    if (_e1561_ == 2139095040u) {
                                                                        phi_4867_ = true;
                                                                    } else {
                                                                        phi_4867_ = (_e1561_ == 0u);
                                                                    }
                                                                    let _e1565_ = phi_4867_;
                                                                    scan_scratch[1] = bitcast<f32>(select(_e1560_, 0u, _e1565_));
                                                                }
                                                            }
                                                            workgroupBarrier();
                                                            let _e1573_ = scan_scratch[0];
                                                            let _e1575_ = scan_scratch[1];
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_4888_ = vec4<f32>(_e1573_, _e829_.y, _e829_.z, _e829_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4888_ = vec4<f32>(_e829_.x, _e1573_, _e829_.z, _e829_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4888_ = vec4<f32>(_e829_.x, _e829_.y, _e1573_, _e829_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4888_ = vec4<f32>(_e829_.x, _e829_.y, _e829_.z, _e1573_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1598_ = phi_4888_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_4899_ = vec4<f32>(_e1575_, _e827_.y, _e827_.z, _e827_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4899_ = vec4<f32>(_e827_.x, _e1575_, _e827_.z, _e827_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4899_ = vec4<f32>(_e827_.x, _e827_.y, _e1575_, _e827_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4899_ = vec4<f32>(_e827_.x, _e827_.y, _e827_.z, _e1575_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1621_ = phi_4899_;
                                                            if _e299_ {
                                                                let _e1623_ = (_e1017_ - _e1526_[1]);
                                                                let _e1627_ = ((_e1203_ * _e1526_[0]) + (_e1204_ * _e1623_));
                                                                let _e1631_ = ((_e1526_[1] + (_e1204_ * _e1526_[0])) + (_e1205_ * _e1623_));
                                                                let _e1635_ = bitcast<u32>(_e1631_);
                                                                let _e1636_ = (_e1635_ & 2139095040u);
                                                                if (_e1636_ == 2139095040u) {
                                                                    phi_4928_ = true;
                                                                } else {
                                                                    phi_4928_ = (_e1636_ == 0u);
                                                                }
                                                                let _e1640_ = phi_4928_;
                                                                let _e1642_ = bitcast<f32>(select(_e1635_, 0u, _e1640_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_4944_ = vec4<f32>(_e1642_, _e841_.y, _e841_.z, _e841_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_4944_ = vec4<f32>(_e841_.x, _e1642_, _e841_.z, _e841_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_4944_ = vec4<f32>(_e841_.x, _e841_.y, _e1642_, _e841_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_4944_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e1642_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1665_ = phi_4944_;
                                                                let _e1666_ = bitcast<u32>(_e1627_);
                                                                let _e1667_ = (_e1666_ & 2139095040u);
                                                                if (_e1667_ == 2139095040u) {
                                                                    phi_4955_ = true;
                                                                } else {
                                                                    phi_4955_ = (_e1667_ == 0u);
                                                                }
                                                                let _e1671_ = phi_4955_;
                                                                let _e1673_ = bitcast<f32>(select(_e1666_, 0u, _e1671_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_4971_ = vec4<f32>(_e1673_, _e839_.y, _e839_.z, _e839_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_4971_ = vec4<f32>(_e839_.x, _e1673_, _e839_.z, _e839_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_4971_ = vec4<f32>(_e839_.x, _e839_.y, _e1673_, _e839_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_4971_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e1673_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1696_ = phi_4971_;
                                                                let _e1697_ = bitcast<u32>(((_e1017_ - (_e1189_ * _e1627_)) - _e1631_));
                                                                let _e1698_ = (_e1697_ & 2139095040u);
                                                                if (_e1698_ == 2139095040u) {
                                                                    phi_4982_ = true;
                                                                } else {
                                                                    phi_4982_ = (_e1698_ == 0u);
                                                                }
                                                                let _e1702_ = phi_4982_;
                                                                let _e1704_ = bitcast<f32>(select(_e1697_, 0u, _e1702_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_4998_ = vec4<f32>(_e1704_, _e837_.y, _e837_.z, _e837_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_4998_ = vec4<f32>(_e837_.x, _e1704_, _e837_.z, _e837_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_4998_ = vec4<f32>(_e837_.x, _e837_.y, _e1704_, _e837_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_4998_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e1704_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1727_ = phi_4998_;
                                                                phi_4999_ = _e1727_;
                                                                phi_5000_ = _e1696_;
                                                                phi_5001_ = _e1665_;
                                                            } else {
                                                                phi_4999_ = _e837_;
                                                                phi_5000_ = _e839_;
                                                                phi_5001_ = _e841_;
                                                            }
                                                            let _e1729_ = phi_4999_;
                                                            let _e1731_ = phi_5000_;
                                                            let _e1733_ = phi_5001_;
                                                            if _e120_ {
                                                                phi_9468_ = _e1470_;
                                                                phi_6342_ = _e823_;
                                                                phi_6343_ = _e825_;
                                                                phi_6344_ = _e831_;
                                                                phi_6345_ = _e833_;
                                                                phi_6346_ = _e835_;
                                                            } else {
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_5015_ = _e818_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5015_ = _e818_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5015_ = _e818_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5015_ = _e818_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1740_ = phi_5015_;
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_5026_ = _e816_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5026_ = _e816_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5026_ = _e816_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5026_ = _e816_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1747_ = phi_5026_;
                                                                let _e1748_ = bitcast<u32>(_e1740_);
                                                                let _e1749_ = (_e1748_ & 2139095040u);
                                                                let _e1750_ = (_e1749_ == 2139095040u);
                                                                if _e1750_ {
                                                                    if ((_e1748_ & 2147483647u) > 2139095040u) {
                                                                        phi_5093_ = 0f;
                                                                    } else {
                                                                        if ((_e1748_ & 2147483648u) == 0u) {
                                                                            phi_5092_ = 64f;
                                                                        } else {
                                                                            phi_5092_ = -64f;
                                                                        }
                                                                        let _e1767_ = phi_5092_;
                                                                        phi_5093_ = _e1767_;
                                                                    }
                                                                    let _e1769_ = phi_5093_;
                                                                    phi_5152_ = _e1769_;
                                                                } else {
                                                                    if (_e1740_ < -64f) {
                                                                        phi_5151_ = -64f;
                                                                    } else {
                                                                        if (_e1740_ > 64f) {
                                                                            phi_5150_ = 64f;
                                                                        } else {
                                                                            if _e1750_ {
                                                                                phi_5144_ = true;
                                                                            } else {
                                                                                phi_5144_ = (_e1749_ == 0u);
                                                                            }
                                                                            let _e1755_ = phi_5144_;
                                                                            phi_5150_ = bitcast<f32>(select(_e1748_, 0u, _e1755_));
                                                                        }
                                                                        let _e1759_ = phi_5150_;
                                                                        phi_5151_ = _e1759_;
                                                                    }
                                                                    let _e1761_ = phi_5151_;
                                                                    phi_5152_ = _e1761_;
                                                                }
                                                                let _e1771_ = phi_5152_;
                                                                let _e1772_ = bitcast<u32>(_e1747_);
                                                                let _e1773_ = (_e1772_ & 2139095040u);
                                                                let _e1774_ = (_e1773_ == 2139095040u);
                                                                if _e1774_ {
                                                                    if ((_e1772_ & 2147483647u) > 2139095040u) {
                                                                        phi_5219_ = 0f;
                                                                    } else {
                                                                        if ((_e1772_ & 2147483648u) == 0u) {
                                                                            phi_5218_ = 64f;
                                                                        } else {
                                                                            phi_5218_ = -64f;
                                                                        }
                                                                        let _e1791_ = phi_5218_;
                                                                        phi_5219_ = _e1791_;
                                                                    }
                                                                    let _e1793_ = phi_5219_;
                                                                    phi_5278_ = _e1793_;
                                                                } else {
                                                                    if (_e1747_ < -64f) {
                                                                        phi_5277_ = -64f;
                                                                    } else {
                                                                        if (_e1747_ > 64f) {
                                                                            phi_5276_ = 64f;
                                                                        } else {
                                                                            if _e1774_ {
                                                                                phi_5270_ = true;
                                                                            } else {
                                                                                phi_5270_ = (_e1773_ == 0u);
                                                                            }
                                                                            let _e1779_ = phi_5270_;
                                                                            phi_5276_ = bitcast<f32>(select(_e1772_, 0u, _e1779_));
                                                                        }
                                                                        let _e1783_ = phi_5276_;
                                                                        phi_5277_ = _e1783_;
                                                                    }
                                                                    let _e1785_ = phi_5277_;
                                                                    phi_5278_ = _e1785_;
                                                                }
                                                                let _e1795_ = phi_5278_;
                                                                let _e1798_ = ((_e938_ * _e1771_) + (_e969_ * _e1795_));
                                                                let _e1800_ = select(-5f, _e1798_, (_e1798_ >= -5f));
                                                                let _e1802_ = select(5f, _e1800_, (_e1800_ <= 5f));
                                                                let _e1804_ = (_e1802_ - _e1802_);
                                                                let _e1821_ = (_e876_ * (bitcast<f32>(((bitcast<u32>((_e1802_ + 12582912f)) + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1804_)) * _e1804_)) * _e1804_)) * _e1804_)) * _e1804_))));
                                                                let _e1822_ = bitcast<u32>(_e1821_);
                                                                let _e1823_ = (_e1822_ & 2139095040u);
                                                                let _e1824_ = (_e1823_ == 2139095040u);
                                                                if _e1824_ {
                                                                    if ((_e1822_ & 2147483647u) > 2139095040u) {
                                                                        phi_5384_ = 0.00001f;
                                                                    } else {
                                                                        if ((_e1822_ & 2147483648u) == 0u) {
                                                                            phi_5383_ = 64f;
                                                                        } else {
                                                                            phi_5383_ = 0.00001f;
                                                                        }
                                                                        let _e1841_ = phi_5383_;
                                                                        phi_5384_ = _e1841_;
                                                                    }
                                                                    let _e1843_ = phi_5384_;
                                                                    phi_5443_ = _e1843_;
                                                                } else {
                                                                    if (_e1821_ < 0.00001f) {
                                                                        phi_5442_ = 0.00001f;
                                                                    } else {
                                                                        if (_e1821_ > 64f) {
                                                                            phi_5441_ = 64f;
                                                                        } else {
                                                                            if _e1824_ {
                                                                                phi_5435_ = true;
                                                                            } else {
                                                                                phi_5435_ = (_e1823_ == 0u);
                                                                            }
                                                                            let _e1829_ = phi_5435_;
                                                                            phi_5441_ = bitcast<f32>(select(_e1822_, 0u, _e1829_));
                                                                        }
                                                                        let _e1833_ = phi_5441_;
                                                                        phi_5442_ = _e1833_;
                                                                    }
                                                                    let _e1835_ = phi_5442_;
                                                                    phi_5443_ = _e1835_;
                                                                }
                                                                let _e1845_ = phi_5443_;
                                                                let _e1849_ = (_e907_ + (_e1000_ * select(0f, _e1771_, (_e1771_ > 0f))));
                                                                let _e1850_ = bitcast<u32>(_e1849_);
                                                                let _e1851_ = (_e1850_ & 2139095040u);
                                                                let _e1852_ = (_e1851_ == 2139095040u);
                                                                if _e1852_ {
                                                                    if ((_e1850_ & 2147483647u) > 2139095040u) {
                                                                        phi_5520_ = 0f;
                                                                    } else {
                                                                        if ((_e1850_ & 2147483648u) == 0u) {
                                                                            phi_5519_ = 64f;
                                                                        } else {
                                                                            phi_5519_ = 0f;
                                                                        }
                                                                        let _e1869_ = phi_5519_;
                                                                        phi_5520_ = _e1869_;
                                                                    }
                                                                    let _e1871_ = phi_5520_;
                                                                    phi_5579_ = _e1871_;
                                                                } else {
                                                                    if (_e1849_ < 0f) {
                                                                        phi_5578_ = 0f;
                                                                    } else {
                                                                        if (_e1849_ > 64f) {
                                                                            phi_5577_ = 64f;
                                                                        } else {
                                                                            if _e1852_ {
                                                                                phi_5571_ = true;
                                                                            } else {
                                                                                phi_5571_ = (_e1851_ == 0u);
                                                                            }
                                                                            let _e1857_ = phi_5571_;
                                                                            phi_5577_ = bitcast<f32>(select(_e1850_, 0u, _e1857_));
                                                                        }
                                                                        let _e1861_ = phi_5577_;
                                                                        phi_5578_ = _e1861_;
                                                                    }
                                                                    let _e1863_ = phi_5578_;
                                                                    phi_5579_ = _e1863_;
                                                                }
                                                                let _e1873_ = phi_5579_;
                                                                let _e1876_ = (1f + (_e1845_ * (_e1845_ + _e1873_)));
                                                                let _e1879_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1876_)));
                                                                let _e1883_ = (_e1879_ + (_e1879_ * (1f - (_e1876_ * _e1879_))));
                                                                let _e1887_ = (_e1883_ + (_e1883_ * (1f - (_e1876_ * _e1883_))));
                                                                let _e1888_ = (_e1845_ * _e1887_);
                                                                let _e1889_ = (_e1845_ * _e1888_);
                                                                if _e299_ {
                                                                    let _e1890_ = (_e1888_ + _e1888_);
                                                                    let _e1891_ = (_e1889_ + _e1889_);
                                                                    phi_5609_ = type_16_(((_e1887_ + _e1887_) - 1f), -(_e1890_), _e1890_, (1f - _e1891_), (_e1890_ * _e1038_), (_e1891_ * _e1038_));
                                                                } else {
                                                                    phi_5609_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e1900_ = phi_5609_;
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_5620_ = _e825_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5620_ = _e825_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5620_ = _e825_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5620_ = _e825_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1907_ = phi_5620_;
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_5631_ = _e823_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5631_ = _e823_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5631_ = _e823_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5631_ = _e823_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1914_ = phi_5631_;
                                                                if _e1236_ {
                                                                } else {
                                                                    let _e1916_ = (_e1234_ & 127u);
                                                                    if (_e1916_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1916_] = _e1900_.member;
                                                                    let _e1921_ = (128u + _e1916_);
                                                                    if (_e1921_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1921_] = _e1900_.member_1_;
                                                                    let _e1925_ = (256u + _e1916_);
                                                                    if (_e1925_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1925_] = _e1900_.member_2_;
                                                                    let _e1929_ = (384u + _e1916_);
                                                                    if (_e1929_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1929_] = _e1900_.member_3_;
                                                                    let _e1933_ = (512u + _e1916_);
                                                                    if (_e1933_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1933_] = _e1900_.member_4_;
                                                                    let _e1937_ = (640u + _e1916_);
                                                                    if (_e1937_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1937_] = _e1900_.member_5_;
                                                                }
                                                                workgroupBarrier();
                                                                if _e1236_ {
                                                                    let _e1940_ = (_e1234_ & 127u);
                                                                    if (_e1940_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1943_ = scan_scratch[_e1940_];
                                                                    let _e1944_ = (128u + _e1940_);
                                                                    if (_e1944_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1947_ = scan_scratch[_e1944_];
                                                                    let _e1948_ = (256u + _e1940_);
                                                                    if (_e1948_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1951_ = scan_scratch[_e1948_];
                                                                    let _e1952_ = (384u + _e1940_);
                                                                    if (_e1952_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1955_ = scan_scratch[_e1952_];
                                                                    let _e1956_ = (512u + _e1940_);
                                                                    if (_e1956_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1959_ = scan_scratch[_e1956_];
                                                                    let _e1960_ = (640u + _e1940_);
                                                                    if (_e1960_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1963_ = scan_scratch[_e1960_];
                                                                    phi_5777_ = type_16_(((_e1900_.member * _e1943_) + (_e1900_.member_1_ * _e1951_)), ((_e1900_.member * _e1947_) + (_e1900_.member_1_ * _e1955_)), ((_e1900_.member_2_ * _e1943_) + (_e1900_.member_3_ * _e1951_)), ((_e1900_.member_2_ * _e1947_) + (_e1900_.member_3_ * _e1955_)), (((_e1900_.member * _e1959_) + (_e1900_.member_1_ * _e1963_)) + _e1900_.member_4_), (((_e1900_.member_2_ * _e1959_) + (_e1900_.member_3_ * _e1963_)) + _e1900_.member_5_));
                                                                    phi_5778_ = type_16_(_e1943_, _e1947_, _e1951_, _e1955_, _e1959_, _e1963_);
                                                                } else {
                                                                    phi_5777_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                    phi_5778_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e1993_ = phi_5777_;
                                                                let _e1995_ = phi_5778_;
                                                                workgroupBarrier();
                                                                if _e1236_ {
                                                                    let _e1996_ = (_e1234_ & 127u);
                                                                    if (_e1996_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1996_] = _e1993_.member;
                                                                    let _e2001_ = (128u + _e1996_);
                                                                    if (_e2001_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2001_] = _e1993_.member_1_;
                                                                    let _e2005_ = (256u + _e1996_);
                                                                    if (_e2005_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2005_] = _e1993_.member_2_;
                                                                    let _e2009_ = (384u + _e1996_);
                                                                    if (_e2009_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2009_] = _e1993_.member_3_;
                                                                    let _e2013_ = (512u + _e1996_);
                                                                    if (_e2013_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2013_] = _e1993_.member_4_;
                                                                    let _e2017_ = (640u + _e1996_);
                                                                    if (_e2017_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2017_] = _e1993_.member_5_;
                                                                }
                                                                workgroupBarrier();
                                                                if _e1341_ {
                                                                    let _e2020_ = (_e1232_ & 127u);
                                                                    if (_e2020_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2023_ = scan_scratch[_e2020_];
                                                                    let _e2024_ = (128u + _e2020_);
                                                                    if (_e2024_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2027_ = scan_scratch[_e2024_];
                                                                    let _e2028_ = (256u + _e2020_);
                                                                    if (_e2028_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2031_ = scan_scratch[_e2028_];
                                                                    let _e2032_ = (384u + _e2020_);
                                                                    if (_e2032_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2035_ = scan_scratch[_e2032_];
                                                                    let _e2036_ = (512u + _e2020_);
                                                                    if (_e2036_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2039_ = scan_scratch[_e2036_];
                                                                    let _e2040_ = (640u + _e2020_);
                                                                    if (_e2040_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2043_ = scan_scratch[_e2040_];
                                                                    phi_5884_ = type_16_(_e2023_, _e2027_, _e2031_, _e2035_, _e2039_, _e2043_);
                                                                } else {
                                                                    phi_5884_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e2046_ = phi_5884_;
                                                                phi_5886_ = 1u;
                                                                phi_5889_ = _e2046_;
                                                                loop {
                                                                    let _e2048_ = phi_5886_;
                                                                    let _e2050_ = phi_5889_;
                                                                    let _e2051_ = (_e2048_ < 128u);
                                                                    if _e2051_ {
                                                                        if _e1341_ {
                                                                            let _e2052_ = (_e1232_ >= _e2048_);
                                                                            if _e2052_ {
                                                                                let _e2054_ = ((_e1232_ - _e2048_) & 127u);
                                                                                if (_e2054_ < 1024u) {
                                                                                } else {
                                                                                    phi_9342_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2057_ = scan_scratch[_e2054_];
                                                                                let _e2058_ = (128u + _e2054_);
                                                                                if (_e2058_ < 1024u) {
                                                                                } else {
                                                                                    phi_9342_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2061_ = scan_scratch[_e2058_];
                                                                                let _e2062_ = (256u + _e2054_);
                                                                                if (_e2062_ < 1024u) {
                                                                                } else {
                                                                                    phi_9342_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2065_ = scan_scratch[_e2062_];
                                                                                let _e2066_ = (384u + _e2054_);
                                                                                if (_e2066_ < 1024u) {
                                                                                } else {
                                                                                    phi_9342_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2069_ = scan_scratch[_e2066_];
                                                                                let _e2070_ = (512u + _e2054_);
                                                                                if (_e2070_ < 1024u) {
                                                                                } else {
                                                                                    phi_9342_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2073_ = scan_scratch[_e2070_];
                                                                                let _e2074_ = (640u + _e2054_);
                                                                                if (_e2074_ < 1024u) {
                                                                                } else {
                                                                                    phi_9342_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2077_ = scan_scratch[_e2074_];
                                                                                phi_5989_ = type_16_(((_e2050_.member * _e2057_) + (_e2050_.member_1_ * _e2065_)), ((_e2050_.member * _e2061_) + (_e2050_.member_1_ * _e2069_)), ((_e2050_.member_2_ * _e2057_) + (_e2050_.member_3_ * _e2065_)), ((_e2050_.member_2_ * _e2061_) + (_e2050_.member_3_ * _e2069_)), (((_e2050_.member * _e2073_) + (_e2050_.member_1_ * _e2077_)) + _e2050_.member_4_), (((_e2050_.member_2_ * _e2073_) + (_e2050_.member_3_ * _e2077_)) + _e2050_.member_5_));
                                                                            } else {
                                                                                phi_5989_ = type_16_();
                                                                            }
                                                                            let _e2106_ = phi_5989_;
                                                                            phi_5991_ = _e2106_;
                                                                            phi_5992_ = select(true, false, _e2052_);
                                                                        } else {
                                                                            phi_5991_ = type_16_();
                                                                            phi_5992_ = true;
                                                                        }
                                                                        let _e2109_ = phi_5991_;
                                                                        let _e2111_ = phi_5992_;
                                                                        if _e2111_ {
                                                                            phi_5996_ = _e2050_;
                                                                        } else {
                                                                            phi_5996_ = _e2109_;
                                                                        }
                                                                        let _e2113_ = phi_5996_;
                                                                        workgroupBarrier();
                                                                        if _e1341_ {
                                                                            let _e2114_ = (_e1232_ & 127u);
                                                                            if (_e2114_ < 1024u) {
                                                                            } else {
                                                                                phi_9342_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2114_] = _e2113_.member;
                                                                            let _e2119_ = (128u + _e2114_);
                                                                            if (_e2119_ < 1024u) {
                                                                            } else {
                                                                                phi_9342_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2119_] = _e2113_.member_1_;
                                                                            let _e2123_ = (256u + _e2114_);
                                                                            if (_e2123_ < 1024u) {
                                                                            } else {
                                                                                phi_9342_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2123_] = _e2113_.member_2_;
                                                                            let _e2127_ = (384u + _e2114_);
                                                                            if (_e2127_ < 1024u) {
                                                                            } else {
                                                                                phi_9342_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2127_] = _e2113_.member_3_;
                                                                            let _e2131_ = (512u + _e2114_);
                                                                            if (_e2131_ < 1024u) {
                                                                            } else {
                                                                                phi_9342_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2131_] = _e2113_.member_4_;
                                                                            let _e2135_ = (640u + _e2114_);
                                                                            if (_e2135_ < 1024u) {
                                                                            } else {
                                                                                phi_9342_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2135_] = _e2113_.member_5_;
                                                                            phi_6049_ = _e2113_;
                                                                        } else {
                                                                            phi_6049_ = _e2050_;
                                                                        }
                                                                        let _e2139_ = phi_6049_;
                                                                        workgroupBarrier();
                                                                        phi_5887_ = (_e2048_ << bitcast<u32>(1i));
                                                                        phi_5890_ = _e2139_;
                                                                    } else {
                                                                        phi_5887_ = u32();
                                                                        phi_5890_ = type_16_();
                                                                    }
                                                                    let _e2143_ = phi_5887_;
                                                                    let _e2145_ = phi_5890_;
                                                                    phi_5886_ = _e2143_;
                                                                    phi_5889_ = _e2145_;
                                                                    phi_9342_ = _e1470_;
                                                                    if !(_e2051_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2148_ = phi_9342_;
                                                                phi_9502_ = _e2148_;
                                                                if _e2148_ {
                                                                    break;
                                                                }
                                                                if _e1471_ {
                                                                    phi_6113_ = array<f32, 2>(_e1907_, _e1914_);
                                                                } else {
                                                                    let _e2150_ = ((_e1234_ - 1u) & 127u);
                                                                    if (_e2150_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2153_ = scan_scratch[_e2150_];
                                                                    let _e2154_ = (128u + _e2150_);
                                                                    if (_e2154_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2157_ = scan_scratch[_e2154_];
                                                                    let _e2158_ = (256u + _e2150_);
                                                                    if (_e2158_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2161_ = scan_scratch[_e2158_];
                                                                    let _e2162_ = (384u + _e2150_);
                                                                    if (_e2162_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2165_ = scan_scratch[_e2162_];
                                                                    let _e2166_ = (512u + _e2150_);
                                                                    if (_e2166_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2169_ = scan_scratch[_e2166_];
                                                                    let _e2170_ = (640u + _e2150_);
                                                                    if (_e2170_ < 1024u) {
                                                                    } else {
                                                                        phi_9502_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2173_ = scan_scratch[_e2170_];
                                                                    phi_6113_ = array<f32, 2>((((_e2153_ * _e1907_) + (_e2157_ * _e1914_)) + _e2169_), (((_e2161_ * _e1907_) + (_e2165_ * _e1914_)) + _e2173_));
                                                                }
                                                                let _e2184_ = phi_6113_;
                                                                if _e1236_ {
                                                                    phi_6136_ = array<f32, 2>((((_e1995_.member * _e2184_[0]) + (_e1995_.member_1_ * _e2184_[1])) + _e1995_.member_4_), (((_e1995_.member_2_ * _e2184_[0]) + (_e1995_.member_3_ * _e2184_[1])) + _e1995_.member_5_));
                                                                } else {
                                                                    phi_6136_ = _e2184_;
                                                                }
                                                                let _e2203_ = phi_6136_;
                                                                workgroupBarrier();
                                                                if _e1527_ {
                                                                    phi_6147_ = 0u;
                                                                } else {
                                                                    if (_e305_ <= 256u) {
                                                                        phi_6146_ = (_e305_ - 1u);
                                                                    } else {
                                                                        phi_6146_ = 255u;
                                                                    }
                                                                    let _e2207_ = phi_6146_;
                                                                    phi_6147_ = _e2207_;
                                                                }
                                                                let _e2209_ = phi_6147_;
                                                                if _e1527_ {
                                                                    if (_e1232_ == 0u) {
                                                                        scan_scratch[0] = _e1907_;
                                                                        scan_scratch[1] = _e1914_;
                                                                    }
                                                                } else {
                                                                    if (_e1232_ == _e2209_) {
                                                                        let _e2227_ = bitcast<u32>((((_e1900_.member * _e2203_[0]) + (_e1900_.member_1_ * _e2203_[1])) + _e1900_.member_4_));
                                                                        let _e2228_ = (_e2227_ & 2139095040u);
                                                                        if (_e2228_ == 2139095040u) {
                                                                            phi_6190_ = true;
                                                                        } else {
                                                                            phi_6190_ = (_e2228_ == 0u);
                                                                        }
                                                                        let _e2232_ = phi_6190_;
                                                                        scan_scratch[0] = bitcast<f32>(select(_e2227_, 0u, _e2232_));
                                                                        let _e2235_ = bitcast<u32>((((_e1900_.member_2_ * _e2203_[0]) + (_e1900_.member_3_ * _e2203_[1])) + _e1900_.member_5_));
                                                                        let _e2236_ = (_e2235_ & 2139095040u);
                                                                        if (_e2236_ == 2139095040u) {
                                                                            phi_6207_ = true;
                                                                        } else {
                                                                            phi_6207_ = (_e2236_ == 0u);
                                                                        }
                                                                        let _e2240_ = phi_6207_;
                                                                        scan_scratch[1] = bitcast<f32>(select(_e2235_, 0u, _e2240_));
                                                                    }
                                                                }
                                                                workgroupBarrier();
                                                                let _e2244_ = scan_scratch[0];
                                                                let _e2245_ = scan_scratch[1];
                                                                workgroupBarrier();
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_6228_ = vec4<f32>(_e2244_, _e825_.y, _e825_.z, _e825_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6228_ = vec4<f32>(_e825_.x, _e2244_, _e825_.z, _e825_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6228_ = vec4<f32>(_e825_.x, _e825_.y, _e2244_, _e825_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6228_ = vec4<f32>(_e825_.x, _e825_.y, _e825_.z, _e2244_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2268_ = phi_6228_;
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_6239_ = vec4<f32>(_e2245_, _e823_.y, _e823_.z, _e823_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6239_ = vec4<f32>(_e823_.x, _e2245_, _e823_.z, _e823_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6239_ = vec4<f32>(_e823_.x, _e823_.y, _e2245_, _e823_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6239_ = vec4<f32>(_e823_.x, _e823_.y, _e823_.z, _e2245_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2291_ = phi_6239_;
                                                                if _e299_ {
                                                                    let _e2293_ = (_e1038_ - _e2203_[1]);
                                                                    let _e2297_ = ((_e1887_ * _e2203_[0]) + (_e1888_ * _e2293_));
                                                                    let _e2301_ = ((_e2203_[1] + (_e1888_ * _e2203_[0])) + (_e1889_ * _e2293_));
                                                                    let _e2305_ = bitcast<u32>(_e2301_);
                                                                    let _e2306_ = (_e2305_ & 2139095040u);
                                                                    if (_e2306_ == 2139095040u) {
                                                                        phi_6268_ = true;
                                                                    } else {
                                                                        phi_6268_ = (_e2306_ == 0u);
                                                                    }
                                                                    let _e2310_ = phi_6268_;
                                                                    let _e2312_ = bitcast<f32>(select(_e2305_, 0u, _e2310_));
                                                                    switch bitcast<i32>(_e845_) {
                                                                        case 0: {
                                                                            phi_6284_ = vec4<f32>(_e2312_, _e835_.y, _e835_.z, _e835_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_6284_ = vec4<f32>(_e835_.x, _e2312_, _e835_.z, _e835_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_6284_ = vec4<f32>(_e835_.x, _e835_.y, _e2312_, _e835_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_6284_ = vec4<f32>(_e835_.x, _e835_.y, _e835_.z, _e2312_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2335_ = phi_6284_;
                                                                    let _e2336_ = bitcast<u32>(_e2297_);
                                                                    let _e2337_ = (_e2336_ & 2139095040u);
                                                                    if (_e2337_ == 2139095040u) {
                                                                        phi_6295_ = true;
                                                                    } else {
                                                                        phi_6295_ = (_e2337_ == 0u);
                                                                    }
                                                                    let _e2341_ = phi_6295_;
                                                                    let _e2343_ = bitcast<f32>(select(_e2336_, 0u, _e2341_));
                                                                    switch bitcast<i32>(_e845_) {
                                                                        case 0: {
                                                                            phi_6311_ = vec4<f32>(_e2343_, _e833_.y, _e833_.z, _e833_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_6311_ = vec4<f32>(_e833_.x, _e2343_, _e833_.z, _e833_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_6311_ = vec4<f32>(_e833_.x, _e833_.y, _e2343_, _e833_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_6311_ = vec4<f32>(_e833_.x, _e833_.y, _e833_.z, _e2343_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2366_ = phi_6311_;
                                                                    let _e2367_ = bitcast<u32>(((_e1038_ - (_e1873_ * _e2297_)) - _e2301_));
                                                                    let _e2368_ = (_e2367_ & 2139095040u);
                                                                    if (_e2368_ == 2139095040u) {
                                                                        phi_6322_ = true;
                                                                    } else {
                                                                        phi_6322_ = (_e2368_ == 0u);
                                                                    }
                                                                    let _e2372_ = phi_6322_;
                                                                    let _e2374_ = bitcast<f32>(select(_e2367_, 0u, _e2372_));
                                                                    switch bitcast<i32>(_e845_) {
                                                                        case 0: {
                                                                            phi_6338_ = vec4<f32>(_e2374_, _e831_.y, _e831_.z, _e831_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_6338_ = vec4<f32>(_e831_.x, _e2374_, _e831_.z, _e831_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_6338_ = vec4<f32>(_e831_.x, _e831_.y, _e2374_, _e831_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_6338_ = vec4<f32>(_e831_.x, _e831_.y, _e831_.z, _e2374_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2397_ = phi_6338_;
                                                                    phi_6339_ = _e2397_;
                                                                    phi_6340_ = _e2366_;
                                                                    phi_6341_ = _e2335_;
                                                                } else {
                                                                    phi_6339_ = _e831_;
                                                                    phi_6340_ = _e833_;
                                                                    phi_6341_ = _e835_;
                                                                }
                                                                let _e2399_ = phi_6339_;
                                                                let _e2401_ = phi_6340_;
                                                                let _e2403_ = phi_6341_;
                                                                phi_9468_ = _e2148_;
                                                                phi_6342_ = _e2291_;
                                                                phi_6343_ = _e2268_;
                                                                phi_6344_ = _e2399_;
                                                                phi_6345_ = _e2401_;
                                                                phi_6346_ = _e2403_;
                                                            }
                                                            let _e2405_ = phi_9468_;
                                                            let _e2407_ = phi_6342_;
                                                            let _e2409_ = phi_6343_;
                                                            let _e2411_ = phi_6344_;
                                                            let _e2413_ = phi_6345_;
                                                            let _e2415_ = phi_6346_;
                                                            phi_9467_ = _e2405_;
                                                            phi_6347_ = _e2407_;
                                                            phi_6348_ = _e2409_;
                                                            phi_6349_ = _e1621_;
                                                            phi_6350_ = _e1598_;
                                                            phi_6351_ = _e2411_;
                                                            phi_6352_ = _e2413_;
                                                            phi_6353_ = _e2415_;
                                                            phi_6354_ = _e1729_;
                                                            phi_6355_ = _e1731_;
                                                            phi_6356_ = _e1733_;
                                                        }
                                                        let _e2417_ = phi_9467_;
                                                        let _e2419_ = phi_6347_;
                                                        let _e2421_ = phi_6348_;
                                                        let _e2423_ = phi_6349_;
                                                        let _e2425_ = phi_6350_;
                                                        let _e2427_ = phi_6351_;
                                                        let _e2429_ = phi_6352_;
                                                        let _e2431_ = phi_6353_;
                                                        let _e2433_ = phi_6354_;
                                                        let _e2435_ = phi_6355_;
                                                        let _e2437_ = phi_6356_;
                                                        phi_9466_ = _e2417_;
                                                        phi_6357_ = _e2419_;
                                                        phi_6358_ = _e2421_;
                                                        phi_6359_ = _e2423_;
                                                        phi_6360_ = _e2425_;
                                                        phi_6361_ = _e2427_;
                                                        phi_6362_ = _e2429_;
                                                        phi_6363_ = _e2431_;
                                                        phi_6364_ = _e2433_;
                                                        phi_6365_ = _e2435_;
                                                        phi_6366_ = _e2437_;
                                                        phi_6367_ = _e1049_;
                                                    } else {
                                                        phi_9466_ = _e821_;
                                                        phi_6357_ = vec4<f32>();
                                                        phi_6358_ = vec4<f32>();
                                                        phi_6359_ = vec4<f32>();
                                                        phi_6360_ = vec4<f32>();
                                                        phi_6361_ = vec4<f32>();
                                                        phi_6362_ = vec4<f32>();
                                                        phi_6363_ = vec4<f32>();
                                                        phi_6364_ = vec4<f32>();
                                                        phi_6365_ = vec4<f32>();
                                                        phi_6366_ = vec4<f32>();
                                                        phi_6367_ = true;
                                                    }
                                                    let _e2439_ = phi_9466_;
                                                    let _e2441_ = phi_6357_;
                                                    let _e2443_ = phi_6358_;
                                                    let _e2445_ = phi_6359_;
                                                    let _e2447_ = phi_6360_;
                                                    let _e2449_ = phi_6361_;
                                                    let _e2451_ = phi_6362_;
                                                    let _e2453_ = phi_6363_;
                                                    let _e2455_ = phi_6364_;
                                                    let _e2457_ = phi_6365_;
                                                    let _e2459_ = phi_6366_;
                                                    let _e2461_ = phi_6367_;
                                                    if _e2461_ {
                                                        let _e2464_ = (1f + (_e876_ * (_e876_ + _e907_)));
                                                        let _e2467_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2464_)));
                                                        let _e2471_ = (_e2467_ + (_e2467_ * (1f - (_e2464_ * _e2467_))));
                                                        let _e2475_ = (_e2471_ + (_e2471_ * (1f - (_e2464_ * _e2471_))));
                                                        let _e2476_ = (_e876_ * _e2475_);
                                                        let _e2477_ = (_e876_ * _e2476_);
                                                        if _e120_ {
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6400_ = _e829_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6400_ = _e829_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6400_ = _e829_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6400_ = _e829_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e3072_ = phi_6400_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6411_ = _e827_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6411_ = _e827_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6411_ = _e827_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6411_ = _e827_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e3079_ = phi_6411_;
                                                            let _e3080_ = array<f32, 2>(_e3072_, _e3079_);
                                                            let _e3081_ = (_e95_ & 255u);
                                                            let _e3082_ = (_e2476_ + _e2476_);
                                                            let _e3083_ = (_e2477_ + _e2477_);
                                                            let _e3085_ = ((_e2475_ + _e2475_) - 1f);
                                                            let _e3086_ = -(_e3082_);
                                                            let _e3087_ = (1f - _e3083_);
                                                            if _e299_ {
                                                                phi_6424_ = (_e3082_ * _e1017_);
                                                            } else {
                                                                phi_6424_ = 0f;
                                                            }
                                                            let _e3090_ = phi_6424_;
                                                            if _e299_ {
                                                                phi_6429_ = (_e3083_ * _e1017_);
                                                            } else {
                                                                phi_6429_ = 0f;
                                                            }
                                                            let _e3093_ = phi_6429_;
                                                            let _e3094_ = (_e3081_ == 0u);
                                                            if _e3094_ {
                                                                if (_e305_ > 0u) {
                                                                    phi_6446_ = (_e3093_ + ((_e3082_ * _e3072_) + (_e3087_ * _e3079_)));
                                                                    phi_6447_ = (_e3090_ + ((_e3085_ * _e3072_) + (_e3086_ * _e3079_)));
                                                                } else {
                                                                    phi_6446_ = _e3093_;
                                                                    phi_6447_ = _e3090_;
                                                                }
                                                                let _e3105_ = phi_6446_;
                                                                let _e3107_ = phi_6447_;
                                                                phi_6448_ = _e3105_;
                                                                phi_6449_ = _e3107_;
                                                            } else {
                                                                phi_6448_ = _e3093_;
                                                                phi_6449_ = _e3090_;
                                                            }
                                                            let _e3109_ = phi_6448_;
                                                            let _e3111_ = phi_6449_;
                                                            let _e3112_ = (_e3081_ < 1024u);
                                                            if _e3112_ {
                                                            } else {
                                                                phi_9502_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e3081_] = _e3111_;
                                                            let _e3114_ = (256u + _e3081_);
                                                            let _e3115_ = (_e3114_ < 1024u);
                                                            if _e3115_ {
                                                            } else {
                                                                phi_9502_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e3114_] = _e3109_;
                                                            workgroupBarrier();
                                                            phi_6464_ = _e3087_;
                                                            phi_6467_ = _e3082_;
                                                            phi_6469_ = _e3086_;
                                                            phi_6471_ = _e3085_;
                                                            phi_6473_ = 1u;
                                                            phi_6475_ = _e3109_;
                                                            phi_6477_ = _e3111_;
                                                            loop {
                                                                let _e3118_ = phi_6464_;
                                                                let _e3120_ = phi_6467_;
                                                                let _e3122_ = phi_6469_;
                                                                let _e3124_ = phi_6471_;
                                                                let _e3126_ = phi_6473_;
                                                                let _e3128_ = phi_6475_;
                                                                let _e3130_ = phi_6477_;
                                                                let _e3131_ = (_e3126_ < 256u);
                                                                if _e3131_ {
                                                                    if (_e3081_ >= _e3126_) {
                                                                        let _e3134_ = ((_e3081_ - _e3126_) & 255u);
                                                                        if (_e3134_ < 1024u) {
                                                                        } else {
                                                                            phi_9492_ = true;
                                                                            break;
                                                                        }
                                                                        let _e3137_ = scan_scratch[_e3134_];
                                                                        let _e3138_ = (256u + _e3134_);
                                                                        if (_e3138_ < 1024u) {
                                                                        } else {
                                                                            phi_9492_ = true;
                                                                            break;
                                                                        }
                                                                        let _e3141_ = scan_scratch[_e3138_];
                                                                        phi_6514_ = (((_e3120_ * _e3137_) + (_e3118_ * _e3141_)) + _e3128_);
                                                                        phi_6515_ = (((_e3124_ * _e3137_) + (_e3122_ * _e3141_)) + _e3130_);
                                                                    } else {
                                                                        phi_6514_ = _e3128_;
                                                                        phi_6515_ = _e3130_;
                                                                    }
                                                                    let _e3151_ = phi_6514_;
                                                                    let _e3153_ = phi_6515_;
                                                                    workgroupBarrier();
                                                                    if _e3112_ {
                                                                    } else {
                                                                        phi_9492_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e3081_] = _e3153_;
                                                                    if _e3115_ {
                                                                    } else {
                                                                        phi_9492_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e3114_] = _e3151_;
                                                                    let _e3157_ = (_e3124_ + _e3118_);
                                                                    workgroupBarrier();
                                                                    phi_6465_ = ((_e3120_ * _e3122_) + (_e3118_ * _e3118_));
                                                                    phi_6468_ = (_e3120_ * _e3157_);
                                                                    phi_6470_ = (_e3122_ * _e3157_);
                                                                    phi_6472_ = ((_e3124_ * _e3124_) + (_e3122_ * _e3120_));
                                                                    phi_6474_ = (_e3126_ << bitcast<u32>(1i));
                                                                    phi_6476_ = _e3151_;
                                                                    phi_6478_ = _e3153_;
                                                                } else {
                                                                    phi_6465_ = f32();
                                                                    phi_6468_ = f32();
                                                                    phi_6470_ = f32();
                                                                    phi_6472_ = f32();
                                                                    phi_6474_ = u32();
                                                                    phi_6476_ = f32();
                                                                    phi_6478_ = f32();
                                                                }
                                                                let _e3166_ = phi_6465_;
                                                                let _e3168_ = phi_6468_;
                                                                let _e3170_ = phi_6470_;
                                                                let _e3172_ = phi_6472_;
                                                                let _e3174_ = phi_6474_;
                                                                let _e3176_ = phi_6476_;
                                                                let _e3178_ = phi_6478_;
                                                                phi_6464_ = _e3166_;
                                                                phi_6467_ = _e3168_;
                                                                phi_6469_ = _e3170_;
                                                                phi_6471_ = _e3172_;
                                                                phi_6473_ = _e3174_;
                                                                phi_6475_ = _e3176_;
                                                                phi_6477_ = _e3178_;
                                                                phi_9492_ = _e2439_;
                                                                if !(_e3131_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e3181_ = phi_9492_;
                                                            phi_9502_ = _e3181_;
                                                            if _e3181_ {
                                                                break;
                                                            }
                                                            if _e3094_ {
                                                                phi_6564_ = _e3080_;
                                                            } else {
                                                                let _e3183_ = ((_e3081_ - 1u) & 255u);
                                                                if (_e3183_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e3186_ = scan_scratch[_e3183_];
                                                                let _e3187_ = (256u + _e3183_);
                                                                if (_e3187_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e3190_ = scan_scratch[_e3187_];
                                                                phi_6564_ = array<f32, 2>(_e3186_, _e3190_);
                                                            }
                                                            let _e3193_ = phi_6564_;
                                                            if (_e305_ > 0u) {
                                                                if (_e305_ <= 256u) {
                                                                    phi_6574_ = (_e305_ - 1u);
                                                                } else {
                                                                    phi_6574_ = 255u;
                                                                }
                                                                let _e3198_ = phi_6574_;
                                                                if (_e3198_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e3201_ = scan_scratch[_e3198_];
                                                                let _e3202_ = bitcast<u32>(_e3201_);
                                                                let _e3203_ = (_e3202_ & 2139095040u);
                                                                if (_e3203_ == 2139095040u) {
                                                                    phi_6592_ = true;
                                                                } else {
                                                                    phi_6592_ = (_e3203_ == 0u);
                                                                }
                                                                let _e3207_ = phi_6592_;
                                                                let _e3210_ = (256u + _e3198_);
                                                                if (_e3210_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e3213_ = scan_scratch[_e3210_];
                                                                let _e3214_ = bitcast<u32>(_e3213_);
                                                                let _e3215_ = (_e3214_ & 2139095040u);
                                                                if (_e3215_ == 2139095040u) {
                                                                    phi_6616_ = true;
                                                                } else {
                                                                    phi_6616_ = (_e3215_ == 0u);
                                                                }
                                                                let _e3219_ = phi_6616_;
                                                                phi_6623_ = array<f32, 2>(bitcast<f32>(select(_e3202_, 0u, _e3207_)), bitcast<f32>(select(_e3214_, 0u, _e3219_)));
                                                            } else {
                                                                phi_6623_ = _e3080_;
                                                            }
                                                            let _e3224_ = phi_6623_;
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6635_ = vec4<f32>(_e3224_[0], _e829_.y, _e829_.z, _e829_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6635_ = vec4<f32>(_e829_.x, _e3224_[0], _e829_.z, _e829_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6635_ = vec4<f32>(_e829_.x, _e829_.y, _e3224_[0], _e829_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6635_ = vec4<f32>(_e829_.x, _e829_.y, _e829_.z, _e3224_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3248_ = phi_6635_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6647_ = vec4<f32>(_e3224_[1], _e827_.y, _e827_.z, _e827_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6647_ = vec4<f32>(_e827_.x, _e3224_[1], _e827_.z, _e827_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6647_ = vec4<f32>(_e827_.x, _e827_.y, _e3224_[1], _e827_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6647_ = vec4<f32>(_e827_.x, _e827_.y, _e827_.z, _e3224_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3272_ = phi_6647_;
                                                            if _e299_ {
                                                                let _e3274_ = (_e1017_ - _e3193_[1]);
                                                                let _e3278_ = ((_e2475_ * _e3193_[0]) + (_e2476_ * _e3274_));
                                                                let _e3282_ = ((_e3193_[1] + (_e2476_ * _e3193_[0])) + (_e2477_ * _e3274_));
                                                                let _e3286_ = bitcast<u32>(_e3282_);
                                                                let _e3287_ = (_e3286_ & 2139095040u);
                                                                if (_e3287_ == 2139095040u) {
                                                                    phi_6676_ = true;
                                                                } else {
                                                                    phi_6676_ = (_e3287_ == 0u);
                                                                }
                                                                let _e3291_ = phi_6676_;
                                                                let _e3293_ = bitcast<f32>(select(_e3286_, 0u, _e3291_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_6692_ = vec4<f32>(_e3293_, _e841_.y, _e841_.z, _e841_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6692_ = vec4<f32>(_e841_.x, _e3293_, _e841_.z, _e841_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6692_ = vec4<f32>(_e841_.x, _e841_.y, _e3293_, _e841_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6692_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e3293_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3316_ = phi_6692_;
                                                                let _e3317_ = bitcast<u32>(_e3278_);
                                                                let _e3318_ = (_e3317_ & 2139095040u);
                                                                if (_e3318_ == 2139095040u) {
                                                                    phi_6703_ = true;
                                                                } else {
                                                                    phi_6703_ = (_e3318_ == 0u);
                                                                }
                                                                let _e3322_ = phi_6703_;
                                                                let _e3324_ = bitcast<f32>(select(_e3317_, 0u, _e3322_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_6719_ = vec4<f32>(_e3324_, _e839_.y, _e839_.z, _e839_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6719_ = vec4<f32>(_e839_.x, _e3324_, _e839_.z, _e839_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6719_ = vec4<f32>(_e839_.x, _e839_.y, _e3324_, _e839_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6719_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e3324_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3347_ = phi_6719_;
                                                                let _e3348_ = bitcast<u32>(((_e1017_ - (_e907_ * _e3278_)) - _e3282_));
                                                                let _e3349_ = (_e3348_ & 2139095040u);
                                                                if (_e3349_ == 2139095040u) {
                                                                    phi_6730_ = true;
                                                                } else {
                                                                    phi_6730_ = (_e3349_ == 0u);
                                                                }
                                                                let _e3353_ = phi_6730_;
                                                                let _e3355_ = bitcast<f32>(select(_e3348_, 0u, _e3353_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_6746_ = vec4<f32>(_e3355_, _e837_.y, _e837_.z, _e837_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6746_ = vec4<f32>(_e837_.x, _e3355_, _e837_.z, _e837_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6746_ = vec4<f32>(_e837_.x, _e837_.y, _e3355_, _e837_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6746_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e3355_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3378_ = phi_6746_;
                                                                phi_6747_ = _e3378_;
                                                                phi_6748_ = _e3347_;
                                                                phi_6749_ = _e3316_;
                                                            } else {
                                                                phi_6747_ = _e837_;
                                                                phi_6748_ = _e839_;
                                                                phi_6749_ = _e841_;
                                                            }
                                                            let _e3380_ = phi_6747_;
                                                            let _e3382_ = phi_6748_;
                                                            let _e3384_ = phi_6749_;
                                                            phi_9505_ = _e3181_;
                                                            phi_7404_ = _e823_;
                                                            phi_7405_ = _e825_;
                                                            phi_7406_ = _e3272_;
                                                            phi_7407_ = _e3248_;
                                                            phi_7408_ = _e831_;
                                                            phi_7409_ = _e833_;
                                                            phi_7410_ = _e835_;
                                                            phi_7411_ = _e3380_;
                                                            phi_7412_ = _e3382_;
                                                            phi_7413_ = _e3384_;
                                                        } else {
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6760_ = _e829_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6760_ = _e829_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6760_ = _e829_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6760_ = _e829_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2484_ = phi_6760_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6771_ = _e827_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6771_ = _e827_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6771_ = _e827_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6771_ = _e827_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2491_ = phi_6771_;
                                                            let _e2492_ = array<f32, 2>(_e2484_, _e2491_);
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6783_ = _e825_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6783_ = _e825_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6783_ = _e825_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6783_ = _e825_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2499_ = phi_6783_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_6794_ = _e823_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6794_ = _e823_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6794_ = _e823_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6794_ = _e823_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2506_ = phi_6794_;
                                                            let _e2507_ = array<f32, 2>(_e2499_, _e2506_);
                                                            let _e2508_ = (_e95_ & 255u);
                                                            let _e2509_ = (_e2476_ + _e2476_);
                                                            let _e2510_ = (_e2477_ + _e2477_);
                                                            let _e2512_ = ((_e2475_ + _e2475_) - 1f);
                                                            let _e2513_ = -(_e2509_);
                                                            let _e2514_ = (1f - _e2510_);
                                                            if _e299_ {
                                                                phi_6807_ = (_e2509_ * _e1017_);
                                                            } else {
                                                                phi_6807_ = 0f;
                                                            }
                                                            let _e2517_ = phi_6807_;
                                                            if _e299_ {
                                                                phi_6812_ = (_e2510_ * _e1017_);
                                                            } else {
                                                                phi_6812_ = 0f;
                                                            }
                                                            let _e2520_ = phi_6812_;
                                                            if _e299_ {
                                                                phi_6817_ = (_e2509_ * _e1038_);
                                                            } else {
                                                                phi_6817_ = 0f;
                                                            }
                                                            let _e2523_ = phi_6817_;
                                                            if _e299_ {
                                                                phi_6822_ = (_e2510_ * _e1038_);
                                                            } else {
                                                                phi_6822_ = 0f;
                                                            }
                                                            let _e2526_ = phi_6822_;
                                                            let _e2527_ = (_e2508_ == 0u);
                                                            if _e2527_ {
                                                                if (_e305_ > 0u) {
                                                                    phi_6847_ = (_e2526_ + ((_e2509_ * _e2499_) + (_e2514_ * _e2506_)));
                                                                    phi_6848_ = (_e2523_ + ((_e2512_ * _e2499_) + (_e2513_ * _e2506_)));
                                                                    phi_6849_ = (_e2520_ + ((_e2509_ * _e2484_) + (_e2514_ * _e2491_)));
                                                                    phi_6850_ = (_e2517_ + ((_e2512_ * _e2484_) + (_e2513_ * _e2491_)));
                                                                } else {
                                                                    phi_6847_ = _e2526_;
                                                                    phi_6848_ = _e2523_;
                                                                    phi_6849_ = _e2520_;
                                                                    phi_6850_ = _e2517_;
                                                                }
                                                                let _e2546_ = phi_6847_;
                                                                let _e2548_ = phi_6848_;
                                                                let _e2550_ = phi_6849_;
                                                                let _e2552_ = phi_6850_;
                                                                phi_6851_ = _e2546_;
                                                                phi_6852_ = _e2548_;
                                                                phi_6853_ = _e2550_;
                                                                phi_6854_ = _e2552_;
                                                            } else {
                                                                phi_6851_ = _e2526_;
                                                                phi_6852_ = _e2523_;
                                                                phi_6853_ = _e2520_;
                                                                phi_6854_ = _e2517_;
                                                            }
                                                            let _e2554_ = phi_6851_;
                                                            let _e2556_ = phi_6852_;
                                                            let _e2558_ = phi_6853_;
                                                            let _e2560_ = phi_6854_;
                                                            let _e2561_ = (_e2508_ < 1024u);
                                                            if _e2561_ {
                                                            } else {
                                                                phi_9502_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2508_] = _e2560_;
                                                            let _e2563_ = (256u + _e2508_);
                                                            let _e2564_ = (_e2563_ < 1024u);
                                                            if _e2564_ {
                                                            } else {
                                                                phi_9502_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2563_] = _e2558_;
                                                            let _e2566_ = (512u + _e2508_);
                                                            let _e2567_ = (_e2566_ < 1024u);
                                                            if _e2567_ {
                                                            } else {
                                                                phi_9502_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2566_] = _e2556_;
                                                            let _e2569_ = (768u + _e2508_);
                                                            let _e2570_ = (_e2569_ < 1024u);
                                                            if _e2570_ {
                                                            } else {
                                                                phi_9502_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2569_] = _e2554_;
                                                            workgroupBarrier();
                                                            phi_6883_ = _e2514_;
                                                            phi_6886_ = _e2509_;
                                                            phi_6888_ = _e2513_;
                                                            phi_6890_ = _e2512_;
                                                            phi_6892_ = 1u;
                                                            phi_6894_ = _e2554_;
                                                            phi_6896_ = _e2556_;
                                                            phi_6898_ = _e2558_;
                                                            phi_6900_ = _e2560_;
                                                            loop {
                                                                let _e2573_ = phi_6883_;
                                                                let _e2575_ = phi_6886_;
                                                                let _e2577_ = phi_6888_;
                                                                let _e2579_ = phi_6890_;
                                                                let _e2581_ = phi_6892_;
                                                                let _e2583_ = phi_6894_;
                                                                let _e2585_ = phi_6896_;
                                                                let _e2587_ = phi_6898_;
                                                                let _e2589_ = phi_6900_;
                                                                let _e2590_ = (_e2581_ < 256u);
                                                                if _e2590_ {
                                                                    if (_e2508_ >= _e2581_) {
                                                                        let _e2593_ = ((_e2508_ - _e2581_) & 255u);
                                                                        if (_e2593_ < 1024u) {
                                                                        } else {
                                                                            phi_9452_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2596_ = scan_scratch[_e2593_];
                                                                        let _e2597_ = (256u + _e2593_);
                                                                        if (_e2597_ < 1024u) {
                                                                        } else {
                                                                            phi_9452_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2600_ = scan_scratch[_e2597_];
                                                                        let _e2601_ = (512u + _e2593_);
                                                                        if (_e2601_ < 1024u) {
                                                                        } else {
                                                                            phi_9452_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2604_ = scan_scratch[_e2601_];
                                                                        let _e2605_ = (768u + _e2593_);
                                                                        if (_e2605_ < 1024u) {
                                                                        } else {
                                                                            phi_9452_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2608_ = scan_scratch[_e2605_];
                                                                        phi_6961_ = (((_e2575_ * _e2604_) + (_e2573_ * _e2608_)) + _e2583_);
                                                                        phi_6962_ = (((_e2579_ * _e2604_) + (_e2577_ * _e2608_)) + _e2585_);
                                                                        phi_6963_ = (((_e2575_ * _e2596_) + (_e2573_ * _e2600_)) + _e2587_);
                                                                        phi_6964_ = (((_e2579_ * _e2596_) + (_e2577_ * _e2600_)) + _e2589_);
                                                                    } else {
                                                                        phi_6961_ = _e2583_;
                                                                        phi_6962_ = _e2585_;
                                                                        phi_6963_ = _e2587_;
                                                                        phi_6964_ = _e2589_;
                                                                    }
                                                                    let _e2626_ = phi_6961_;
                                                                    let _e2628_ = phi_6962_;
                                                                    let _e2630_ = phi_6963_;
                                                                    let _e2632_ = phi_6964_;
                                                                    workgroupBarrier();
                                                                    if _e2561_ {
                                                                    } else {
                                                                        phi_9452_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2508_] = _e2632_;
                                                                    if _e2564_ {
                                                                    } else {
                                                                        phi_9452_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2563_] = _e2630_;
                                                                    if _e2567_ {
                                                                    } else {
                                                                        phi_9452_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2566_] = _e2628_;
                                                                    if _e2570_ {
                                                                    } else {
                                                                        phi_9452_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2569_] = _e2626_;
                                                                    let _e2636_ = (_e2579_ + _e2573_);
                                                                    workgroupBarrier();
                                                                    phi_6884_ = ((_e2575_ * _e2577_) + (_e2573_ * _e2573_));
                                                                    phi_6887_ = (_e2575_ * _e2636_);
                                                                    phi_6889_ = (_e2577_ * _e2636_);
                                                                    phi_6891_ = ((_e2579_ * _e2579_) + (_e2577_ * _e2575_));
                                                                    phi_6893_ = (_e2581_ << bitcast<u32>(1i));
                                                                    phi_6895_ = _e2626_;
                                                                    phi_6897_ = _e2628_;
                                                                    phi_6899_ = _e2630_;
                                                                    phi_6901_ = _e2632_;
                                                                } else {
                                                                    phi_6884_ = f32();
                                                                    phi_6887_ = f32();
                                                                    phi_6889_ = f32();
                                                                    phi_6891_ = f32();
                                                                    phi_6893_ = u32();
                                                                    phi_6895_ = f32();
                                                                    phi_6897_ = f32();
                                                                    phi_6899_ = f32();
                                                                    phi_6901_ = f32();
                                                                }
                                                                let _e2645_ = phi_6884_;
                                                                let _e2647_ = phi_6887_;
                                                                let _e2649_ = phi_6889_;
                                                                let _e2651_ = phi_6891_;
                                                                let _e2653_ = phi_6893_;
                                                                let _e2655_ = phi_6895_;
                                                                let _e2657_ = phi_6897_;
                                                                let _e2659_ = phi_6899_;
                                                                let _e2661_ = phi_6901_;
                                                                phi_6883_ = _e2645_;
                                                                phi_6886_ = _e2647_;
                                                                phi_6888_ = _e2649_;
                                                                phi_6890_ = _e2651_;
                                                                phi_6892_ = _e2653_;
                                                                phi_6894_ = _e2655_;
                                                                phi_6896_ = _e2657_;
                                                                phi_6898_ = _e2659_;
                                                                phi_6900_ = _e2661_;
                                                                phi_9452_ = _e2439_;
                                                                if !(_e2590_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e2664_ = phi_9452_;
                                                            phi_9502_ = _e2664_;
                                                            if _e2664_ {
                                                                break;
                                                            }
                                                            if _e2527_ {
                                                                phi_7044_ = _e2507_;
                                                                phi_7045_ = _e2492_;
                                                            } else {
                                                                let _e2666_ = ((_e2508_ - 1u) & 255u);
                                                                if (_e2666_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2669_ = scan_scratch[_e2666_];
                                                                let _e2670_ = (256u + _e2666_);
                                                                if (_e2670_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2673_ = scan_scratch[_e2670_];
                                                                let _e2675_ = (512u + _e2666_);
                                                                if (_e2675_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2678_ = scan_scratch[_e2675_];
                                                                let _e2679_ = (768u + _e2666_);
                                                                if (_e2679_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2682_ = scan_scratch[_e2679_];
                                                                phi_7044_ = array<f32, 2>(_e2678_, _e2682_);
                                                                phi_7045_ = array<f32, 2>(_e2669_, _e2673_);
                                                            }
                                                            let _e2685_ = phi_7044_;
                                                            let _e2687_ = phi_7045_;
                                                            if (_e305_ > 0u) {
                                                                if (_e305_ <= 256u) {
                                                                    phi_7055_ = (_e305_ - 1u);
                                                                } else {
                                                                    phi_7055_ = 255u;
                                                                }
                                                                let _e2692_ = phi_7055_;
                                                                if (_e2692_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2695_ = scan_scratch[_e2692_];
                                                                let _e2696_ = bitcast<u32>(_e2695_);
                                                                let _e2697_ = (_e2696_ & 2139095040u);
                                                                if (_e2697_ == 2139095040u) {
                                                                    phi_7073_ = true;
                                                                } else {
                                                                    phi_7073_ = (_e2697_ == 0u);
                                                                }
                                                                let _e2701_ = phi_7073_;
                                                                let _e2704_ = (256u + _e2692_);
                                                                if (_e2704_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2707_ = scan_scratch[_e2704_];
                                                                let _e2708_ = bitcast<u32>(_e2707_);
                                                                let _e2709_ = (_e2708_ & 2139095040u);
                                                                if (_e2709_ == 2139095040u) {
                                                                    phi_7097_ = true;
                                                                } else {
                                                                    phi_7097_ = (_e2709_ == 0u);
                                                                }
                                                                let _e2713_ = phi_7097_;
                                                                let _e2717_ = (512u + _e2692_);
                                                                if (_e2717_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2720_ = scan_scratch[_e2717_];
                                                                let _e2721_ = bitcast<u32>(_e2720_);
                                                                let _e2722_ = (_e2721_ & 2139095040u);
                                                                if (_e2722_ == 2139095040u) {
                                                                    phi_7122_ = true;
                                                                } else {
                                                                    phi_7122_ = (_e2722_ == 0u);
                                                                }
                                                                let _e2726_ = phi_7122_;
                                                                let _e2729_ = (768u + _e2692_);
                                                                if (_e2729_ < 1024u) {
                                                                } else {
                                                                    phi_9502_ = true;
                                                                    break;
                                                                }
                                                                let _e2732_ = scan_scratch[_e2729_];
                                                                let _e2733_ = bitcast<u32>(_e2732_);
                                                                let _e2734_ = (_e2733_ & 2139095040u);
                                                                if (_e2734_ == 2139095040u) {
                                                                    phi_7146_ = true;
                                                                } else {
                                                                    phi_7146_ = (_e2734_ == 0u);
                                                                }
                                                                let _e2738_ = phi_7146_;
                                                                phi_7153_ = array<f32, 2>(bitcast<f32>(select(_e2721_, 0u, _e2726_)), bitcast<f32>(select(_e2733_, 0u, _e2738_)));
                                                                phi_7154_ = array<f32, 2>(bitcast<f32>(select(_e2696_, 0u, _e2701_)), bitcast<f32>(select(_e2708_, 0u, _e2713_)));
                                                            } else {
                                                                phi_7153_ = _e2507_;
                                                                phi_7154_ = _e2492_;
                                                            }
                                                            let _e2743_ = phi_7153_;
                                                            let _e2745_ = phi_7154_;
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_7166_ = vec4<f32>(_e2745_[0], _e829_.y, _e829_.z, _e829_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7166_ = vec4<f32>(_e829_.x, _e2745_[0], _e829_.z, _e829_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7166_ = vec4<f32>(_e829_.x, _e829_.y, _e2745_[0], _e829_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7166_ = vec4<f32>(_e829_.x, _e829_.y, _e829_.z, _e2745_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2769_ = phi_7166_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_7178_ = vec4<f32>(_e2745_[1], _e827_.y, _e827_.z, _e827_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7178_ = vec4<f32>(_e827_.x, _e2745_[1], _e827_.z, _e827_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7178_ = vec4<f32>(_e827_.x, _e827_.y, _e2745_[1], _e827_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7178_ = vec4<f32>(_e827_.x, _e827_.y, _e827_.z, _e2745_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2793_ = phi_7178_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_7190_ = vec4<f32>(_e2743_[0], _e825_.y, _e825_.z, _e825_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7190_ = vec4<f32>(_e825_.x, _e2743_[0], _e825_.z, _e825_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7190_ = vec4<f32>(_e825_.x, _e825_.y, _e2743_[0], _e825_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7190_ = vec4<f32>(_e825_.x, _e825_.y, _e825_.z, _e2743_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2817_ = phi_7190_;
                                                            switch bitcast<i32>(_e845_) {
                                                                case 0: {
                                                                    phi_7202_ = vec4<f32>(_e2743_[1], _e823_.y, _e823_.z, _e823_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7202_ = vec4<f32>(_e823_.x, _e2743_[1], _e823_.z, _e823_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7202_ = vec4<f32>(_e823_.x, _e823_.y, _e2743_[1], _e823_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7202_ = vec4<f32>(_e823_.x, _e823_.y, _e823_.z, _e2743_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2841_ = phi_7202_;
                                                            if _e299_ {
                                                                let _e2843_ = (_e1017_ - _e2687_[1]);
                                                                let _e2847_ = ((_e2475_ * _e2687_[0]) + (_e2476_ * _e2843_));
                                                                let _e2851_ = ((_e2687_[1] + (_e2476_ * _e2687_[0])) + (_e2477_ * _e2843_));
                                                                let _e2855_ = bitcast<u32>(_e2851_);
                                                                let _e2856_ = (_e2855_ & 2139095040u);
                                                                if (_e2856_ == 2139095040u) {
                                                                    phi_7231_ = true;
                                                                } else {
                                                                    phi_7231_ = (_e2856_ == 0u);
                                                                }
                                                                let _e2860_ = phi_7231_;
                                                                let _e2862_ = bitcast<f32>(select(_e2855_, 0u, _e2860_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_7247_ = vec4<f32>(_e2862_, _e841_.y, _e841_.z, _e841_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7247_ = vec4<f32>(_e841_.x, _e2862_, _e841_.z, _e841_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7247_ = vec4<f32>(_e841_.x, _e841_.y, _e2862_, _e841_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7247_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e2862_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2885_ = phi_7247_;
                                                                let _e2886_ = bitcast<u32>(_e2847_);
                                                                let _e2887_ = (_e2886_ & 2139095040u);
                                                                if (_e2887_ == 2139095040u) {
                                                                    phi_7258_ = true;
                                                                } else {
                                                                    phi_7258_ = (_e2887_ == 0u);
                                                                }
                                                                let _e2891_ = phi_7258_;
                                                                let _e2893_ = bitcast<f32>(select(_e2886_, 0u, _e2891_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_7274_ = vec4<f32>(_e2893_, _e839_.y, _e839_.z, _e839_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7274_ = vec4<f32>(_e839_.x, _e2893_, _e839_.z, _e839_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7274_ = vec4<f32>(_e839_.x, _e839_.y, _e2893_, _e839_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7274_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e2893_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2916_ = phi_7274_;
                                                                let _e2917_ = bitcast<u32>(((_e1017_ - (_e907_ * _e2847_)) - _e2851_));
                                                                let _e2918_ = (_e2917_ & 2139095040u);
                                                                if (_e2918_ == 2139095040u) {
                                                                    phi_7285_ = true;
                                                                } else {
                                                                    phi_7285_ = (_e2918_ == 0u);
                                                                }
                                                                let _e2922_ = phi_7285_;
                                                                let _e2924_ = bitcast<f32>(select(_e2917_, 0u, _e2922_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_7301_ = vec4<f32>(_e2924_, _e837_.y, _e837_.z, _e837_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7301_ = vec4<f32>(_e837_.x, _e2924_, _e837_.z, _e837_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7301_ = vec4<f32>(_e837_.x, _e837_.y, _e2924_, _e837_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7301_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e2924_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2947_ = phi_7301_;
                                                                let _e2949_ = (_e1038_ - _e2685_[1]);
                                                                let _e2953_ = ((_e2475_ * _e2685_[0]) + (_e2476_ * _e2949_));
                                                                let _e2957_ = ((_e2685_[1] + (_e2476_ * _e2685_[0])) + (_e2477_ * _e2949_));
                                                                let _e2961_ = bitcast<u32>(_e2957_);
                                                                let _e2962_ = (_e2961_ & 2139095040u);
                                                                if (_e2962_ == 2139095040u) {
                                                                    phi_7327_ = true;
                                                                } else {
                                                                    phi_7327_ = (_e2962_ == 0u);
                                                                }
                                                                let _e2966_ = phi_7327_;
                                                                let _e2968_ = bitcast<f32>(select(_e2961_, 0u, _e2966_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_7343_ = vec4<f32>(_e2968_, _e835_.y, _e835_.z, _e835_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7343_ = vec4<f32>(_e835_.x, _e2968_, _e835_.z, _e835_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7343_ = vec4<f32>(_e835_.x, _e835_.y, _e2968_, _e835_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7343_ = vec4<f32>(_e835_.x, _e835_.y, _e835_.z, _e2968_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2991_ = phi_7343_;
                                                                let _e2992_ = bitcast<u32>(_e2953_);
                                                                let _e2993_ = (_e2992_ & 2139095040u);
                                                                if (_e2993_ == 2139095040u) {
                                                                    phi_7354_ = true;
                                                                } else {
                                                                    phi_7354_ = (_e2993_ == 0u);
                                                                }
                                                                let _e2997_ = phi_7354_;
                                                                let _e2999_ = bitcast<f32>(select(_e2992_, 0u, _e2997_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_7370_ = vec4<f32>(_e2999_, _e833_.y, _e833_.z, _e833_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7370_ = vec4<f32>(_e833_.x, _e2999_, _e833_.z, _e833_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7370_ = vec4<f32>(_e833_.x, _e833_.y, _e2999_, _e833_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7370_ = vec4<f32>(_e833_.x, _e833_.y, _e833_.z, _e2999_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3022_ = phi_7370_;
                                                                let _e3023_ = bitcast<u32>(((_e1038_ - (_e907_ * _e2953_)) - _e2957_));
                                                                let _e3024_ = (_e3023_ & 2139095040u);
                                                                if (_e3024_ == 2139095040u) {
                                                                    phi_7381_ = true;
                                                                } else {
                                                                    phi_7381_ = (_e3024_ == 0u);
                                                                }
                                                                let _e3028_ = phi_7381_;
                                                                let _e3030_ = bitcast<f32>(select(_e3023_, 0u, _e3028_));
                                                                switch bitcast<i32>(_e845_) {
                                                                    case 0: {
                                                                        phi_7397_ = vec4<f32>(_e3030_, _e831_.y, _e831_.z, _e831_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7397_ = vec4<f32>(_e831_.x, _e3030_, _e831_.z, _e831_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7397_ = vec4<f32>(_e831_.x, _e831_.y, _e3030_, _e831_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7397_ = vec4<f32>(_e831_.x, _e831_.y, _e831_.z, _e3030_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3053_ = phi_7397_;
                                                                phi_7398_ = _e3053_;
                                                                phi_7399_ = _e3022_;
                                                                phi_7400_ = _e2991_;
                                                                phi_7401_ = _e2947_;
                                                                phi_7402_ = _e2916_;
                                                                phi_7403_ = _e2885_;
                                                            } else {
                                                                phi_7398_ = _e831_;
                                                                phi_7399_ = _e833_;
                                                                phi_7400_ = _e835_;
                                                                phi_7401_ = _e837_;
                                                                phi_7402_ = _e839_;
                                                                phi_7403_ = _e841_;
                                                            }
                                                            let _e3055_ = phi_7398_;
                                                            let _e3057_ = phi_7399_;
                                                            let _e3059_ = phi_7400_;
                                                            let _e3061_ = phi_7401_;
                                                            let _e3063_ = phi_7402_;
                                                            let _e3065_ = phi_7403_;
                                                            phi_9505_ = _e2664_;
                                                            phi_7404_ = _e2841_;
                                                            phi_7405_ = _e2817_;
                                                            phi_7406_ = _e2793_;
                                                            phi_7407_ = _e2769_;
                                                            phi_7408_ = _e3055_;
                                                            phi_7409_ = _e3057_;
                                                            phi_7410_ = _e3059_;
                                                            phi_7411_ = _e3061_;
                                                            phi_7412_ = _e3063_;
                                                            phi_7413_ = _e3065_;
                                                        }
                                                        let _e3386_ = phi_9505_;
                                                        let _e3388_ = phi_7404_;
                                                        let _e3390_ = phi_7405_;
                                                        let _e3392_ = phi_7406_;
                                                        let _e3394_ = phi_7407_;
                                                        let _e3396_ = phi_7408_;
                                                        let _e3398_ = phi_7409_;
                                                        let _e3400_ = phi_7410_;
                                                        let _e3402_ = phi_7411_;
                                                        let _e3404_ = phi_7412_;
                                                        let _e3406_ = phi_7413_;
                                                        phi_9504_ = _e3386_;
                                                        phi_7414_ = _e3388_;
                                                        phi_7415_ = _e3390_;
                                                        phi_7416_ = _e3392_;
                                                        phi_7417_ = _e3394_;
                                                        phi_7418_ = _e3396_;
                                                        phi_7419_ = _e3398_;
                                                        phi_7420_ = _e3400_;
                                                        phi_7421_ = _e3402_;
                                                        phi_7422_ = _e3404_;
                                                        phi_7423_ = _e3406_;
                                                    } else {
                                                        phi_9504_ = _e2439_;
                                                        phi_7414_ = _e2441_;
                                                        phi_7415_ = _e2443_;
                                                        phi_7416_ = _e2445_;
                                                        phi_7417_ = _e2447_;
                                                        phi_7418_ = _e2449_;
                                                        phi_7419_ = _e2451_;
                                                        phi_7420_ = _e2453_;
                                                        phi_7421_ = _e2455_;
                                                        phi_7422_ = _e2457_;
                                                        phi_7423_ = _e2459_;
                                                    }
                                                    let _e3408_ = phi_9504_;
                                                    let _e3410_ = phi_7414_;
                                                    let _e3412_ = phi_7415_;
                                                    let _e3414_ = phi_7416_;
                                                    let _e3416_ = phi_7417_;
                                                    let _e3418_ = phi_7418_;
                                                    let _e3420_ = phi_7419_;
                                                    let _e3422_ = phi_7420_;
                                                    let _e3424_ = phi_7421_;
                                                    let _e3426_ = phi_7422_;
                                                    let _e3428_ = phi_7423_;
                                                    phi_9503_ = _e3408_;
                                                    phi_2861_ = _e3410_;
                                                    phi_2864_ = _e3412_;
                                                    phi_2866_ = _e3414_;
                                                    phi_2868_ = _e3416_;
                                                    phi_2870_ = _e3418_;
                                                    phi_2872_ = _e3420_;
                                                    phi_2874_ = _e3422_;
                                                    phi_2876_ = _e3424_;
                                                    phi_2878_ = _e3426_;
                                                    phi_2880_ = _e3428_;
                                                    phi_2882_ = (_e843_ + 1u);
                                                } else {
                                                    phi_9503_ = _e821_;
                                                    phi_2861_ = vec4<f32>();
                                                    phi_2864_ = vec4<f32>();
                                                    phi_2866_ = vec4<f32>();
                                                    phi_2868_ = vec4<f32>();
                                                    phi_2870_ = vec4<f32>();
                                                    phi_2872_ = vec4<f32>();
                                                    phi_2874_ = vec4<f32>();
                                                    phi_2876_ = vec4<f32>();
                                                    phi_2878_ = vec4<f32>();
                                                    phi_2880_ = vec4<f32>();
                                                    phi_2882_ = u32();
                                                }
                                                let _e3431_ = phi_9503_;
                                                let _e3433_ = phi_2861_;
                                                let _e3435_ = phi_2864_;
                                                let _e3437_ = phi_2866_;
                                                let _e3439_ = phi_2868_;
                                                let _e3441_ = phi_2870_;
                                                let _e3443_ = phi_2872_;
                                                let _e3445_ = phi_2874_;
                                                let _e3447_ = phi_2876_;
                                                let _e3449_ = phi_2878_;
                                                let _e3451_ = phi_2880_;
                                                let _e3453_ = phi_2882_;
                                                phi_9092_ = _e3431_;
                                                phi_2860_ = _e3433_;
                                                phi_2863_ = _e3435_;
                                                phi_2865_ = _e3437_;
                                                phi_2867_ = _e3439_;
                                                phi_2869_ = _e3441_;
                                                phi_2871_ = _e3443_;
                                                phi_2873_ = _e3445_;
                                                phi_2875_ = _e3447_;
                                                phi_2877_ = _e3449_;
                                                phi_2879_ = _e3451_;
                                                phi_2881_ = _e3453_;
                                                phi_9502_ = _e3431_;
                                                if !(_e844_) {
                                                    break;
                                                }
                                            }
                                            let _e3456_ = phi_9502_;
                                            phi_9683_ = _e3456_;
                                            if _e3456_ {
                                                break;
                                            }
                                            if _e299_ {
                                                if (_e127_ == 2u) {
                                                    let _e4117_ = (_e482_ * _e129_);
                                                    let _e4118_ = (_e4117_ < _e91_);
                                                    if _e4118_ {
                                                        if _e4118_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e4122_ = local_22_;
                                                        outputs.member[_e4117_] = _e4122_;
                                                    }
                                                    let _e4123_ = (_e4117_ + 1u);
                                                    let _e4124_ = (_e4123_ < _e91_);
                                                    if _e4124_ {
                                                        if _e4124_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e4128_ = local_23_;
                                                        outputs.member[_e4123_] = _e4128_;
                                                    }
                                                    let _e4129_ = (_e4117_ + 2u);
                                                    let _e4130_ = (_e4129_ < _e91_);
                                                    if _e4130_ {
                                                        if _e4130_ {
                                                        } else {
                                                            phi_9683_ = true;
                                                            break;
                                                        }
                                                        let _e4134_ = local_24_;
                                                        outputs.member[_e4129_] = _e4134_;
                                                    }
                                                    if _e120_ {
                                                    } else {
                                                        let _e4135_ = (_e4117_ + 3u);
                                                        let _e4136_ = (_e4135_ < _e91_);
                                                        if _e4136_ {
                                                            if _e4136_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e4140_ = local_25_;
                                                            outputs.member[_e4135_] = _e4140_;
                                                        }
                                                        let _e4141_ = (_e4117_ + 4u);
                                                        let _e4142_ = (_e4141_ < _e91_);
                                                        if _e4142_ {
                                                            if _e4142_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e4146_ = local_26_;
                                                            outputs.member[_e4141_] = _e4146_;
                                                        }
                                                        let _e4147_ = (_e4117_ + 5u);
                                                        let _e4148_ = (_e4147_ < _e91_);
                                                        if _e4148_ {
                                                            if _e4148_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e4152_ = local_27_;
                                                            outputs.member[_e4147_] = _e4152_;
                                                        }
                                                    }
                                                } else {
                                                    let _e3472_ = local;
                                                    let _e3477_ = local_1_;
                                                    let _e3482_ = local_2_;
                                                    let _e3487_ = local_3_;
                                                    let _e3496_ = local_4_;
                                                    let _e3501_ = local_5_;
                                                    let _e3506_ = local_6_;
                                                    let _e3511_ = local_7_;
                                                    let _e3518_ = bitcast<u32>((((_e186_.x * _e744_.member.x) + (_e172_.x * _e3472_.x)) + (_e179_.x * _e3496_.x)));
                                                    let _e3519_ = (_e3518_ & 2139095040u);
                                                    if (_e3519_ == 2139095040u) {
                                                        phi_7555_ = true;
                                                    } else {
                                                        phi_7555_ = (_e3519_ == 0u);
                                                    }
                                                    let _e3523_ = phi_7555_;
                                                    let _e3525_ = bitcast<f32>(select(_e3518_, 0u, _e3523_));
                                                    let _e3526_ = bitcast<u32>((((_e186_.y * _e744_.member.y) + (_e172_.y * _e3477_.y)) + (_e179_.y * _e3501_.y)));
                                                    let _e3527_ = (_e3526_ & 2139095040u);
                                                    if (_e3527_ == 2139095040u) {
                                                        phi_7571_ = true;
                                                    } else {
                                                        phi_7571_ = (_e3527_ == 0u);
                                                    }
                                                    let _e3531_ = phi_7571_;
                                                    let _e3533_ = bitcast<f32>(select(_e3526_, 0u, _e3531_));
                                                    let _e3534_ = bitcast<u32>((((_e186_.z * _e744_.member.z) + (_e172_.z * _e3482_.z)) + (_e179_.z * _e3506_.z)));
                                                    let _e3535_ = (_e3534_ & 2139095040u);
                                                    if (_e3535_ == 2139095040u) {
                                                        phi_7587_ = true;
                                                    } else {
                                                        phi_7587_ = (_e3535_ == 0u);
                                                    }
                                                    let _e3539_ = phi_7587_;
                                                    let _e3541_ = bitcast<f32>(select(_e3534_, 0u, _e3539_));
                                                    let _e3542_ = bitcast<u32>((((_e186_.w * _e744_.member.w) + (_e172_.w * _e3487_.w)) + (_e179_.w * _e3511_.w)));
                                                    let _e3543_ = (_e3542_ & 2139095040u);
                                                    if (_e3543_ == 2139095040u) {
                                                        phi_7603_ = true;
                                                    } else {
                                                        phi_7603_ = (_e3543_ == 0u);
                                                    }
                                                    let _e3547_ = phi_7603_;
                                                    let _e3549_ = bitcast<f32>(select(_e3542_, 0u, _e3547_));
                                                    let _e3550_ = (_e482_ * _e128_);
                                                    if _e120_ {
                                                        let _e3969_ = bitcast<u32>(_e3525_);
                                                        let _e3970_ = (_e3969_ & 2139095040u);
                                                        if (_e3970_ == 2139095040u) {
                                                            phi_7623_ = true;
                                                        } else {
                                                            phi_7623_ = (_e3970_ == 0u);
                                                        }
                                                        let _e3974_ = phi_7623_;
                                                        let _e3976_ = bitcast<f32>(select(_e3969_, 0u, _e3974_));
                                                        let _e3977_ = bitcast<u32>(_e3533_);
                                                        let _e3978_ = (_e3977_ & 2139095040u);
                                                        if (_e3978_ == 2139095040u) {
                                                            phi_7639_ = true;
                                                        } else {
                                                            phi_7639_ = (_e3978_ == 0u);
                                                        }
                                                        let _e3982_ = phi_7639_;
                                                        let _e3984_ = bitcast<f32>(select(_e3977_, 0u, _e3982_));
                                                        let _e3985_ = bitcast<u32>(_e3541_);
                                                        let _e3986_ = (_e3985_ & 2139095040u);
                                                        if (_e3986_ == 2139095040u) {
                                                            phi_7655_ = true;
                                                        } else {
                                                            phi_7655_ = (_e3986_ == 0u);
                                                        }
                                                        let _e3990_ = phi_7655_;
                                                        let _e3992_ = bitcast<f32>(select(_e3985_, 0u, _e3990_));
                                                        let _e3993_ = bitcast<u32>(_e3549_);
                                                        let _e3994_ = (_e3993_ & 2139095040u);
                                                        if (_e3994_ == 2139095040u) {
                                                            phi_7671_ = true;
                                                        } else {
                                                            phi_7671_ = (_e3994_ == 0u);
                                                        }
                                                        let _e3998_ = phi_7671_;
                                                        let _e4000_ = bitcast<f32>(select(_e3993_, 0u, _e3998_));
                                                        let _e4045_ = bitcast<u32>((((_e193_.x * _e3976_) + (_e200_.x * _e3984_)) + ((_e207_.x * _e3992_) + (_e214_.x * _e4000_))));
                                                        let _e4046_ = (_e4045_ & 2139095040u);
                                                        if (_e4046_ == 2139095040u) {
                                                            phi_7731_ = true;
                                                        } else {
                                                            phi_7731_ = (_e4046_ == 0u);
                                                        }
                                                        let _e4050_ = phi_7731_;
                                                        let _e4053_ = bitcast<u32>((((_e193_.y * _e3976_) + (_e200_.y * _e3984_)) + ((_e207_.y * _e3992_) + (_e214_.y * _e4000_))));
                                                        let _e4054_ = (_e4053_ & 2139095040u);
                                                        if (_e4054_ == 2139095040u) {
                                                            phi_7747_ = true;
                                                        } else {
                                                            phi_7747_ = (_e4054_ == 0u);
                                                        }
                                                        let _e4058_ = phi_7747_;
                                                        let _e4061_ = bitcast<u32>((((_e193_.z * _e3976_) + (_e200_.z * _e3984_)) + ((_e207_.z * _e3992_) + (_e214_.z * _e4000_))));
                                                        let _e4062_ = (_e4061_ & 2139095040u);
                                                        if (_e4062_ == 2139095040u) {
                                                            phi_7763_ = true;
                                                        } else {
                                                            phi_7763_ = (_e4062_ == 0u);
                                                        }
                                                        let _e4066_ = phi_7763_;
                                                        let _e4069_ = bitcast<u32>((((_e193_.w * _e3976_) + (_e200_.w * _e3984_)) + ((_e207_.w * _e3992_) + (_e214_.w * _e4000_))));
                                                        let _e4070_ = (_e4069_ & 2139095040u);
                                                        if (_e4070_ == 2139095040u) {
                                                            phi_7779_ = true;
                                                        } else {
                                                            phi_7779_ = (_e4070_ == 0u);
                                                        }
                                                        let _e4074_ = phi_7779_;
                                                        let _e4078_ = (_e3550_ < _e91_);
                                                        if _e4078_ {
                                                            if _e4078_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3550_] = vec4<f32>(bitcast<f32>(select(_e4045_, 0u, _e4050_)), bitcast<f32>(select(_e4053_, 0u, _e4058_)), bitcast<f32>(select(_e4061_, 0u, _e4066_)), bitcast<f32>(select(_e4069_, 0u, _e4074_)));
                                                        }
                                                    } else {
                                                        let _e3560_ = local_8_;
                                                        let _e3564_ = local_9_;
                                                        let _e3568_ = local_10_;
                                                        let _e3572_ = local_11_;
                                                        let _e3580_ = local_12_;
                                                        let _e3584_ = local_13_;
                                                        let _e3588_ = local_14_;
                                                        let _e3592_ = local_15_;
                                                        let _e3599_ = bitcast<u32>((((_e186_.x * _e744_.member_1_.x) + (_e172_.x * _e3560_.x)) + (_e179_.x * _e3580_.x)));
                                                        let _e3600_ = (_e3599_ & 2139095040u);
                                                        if (_e3600_ == 2139095040u) {
                                                            phi_7850_ = true;
                                                        } else {
                                                            phi_7850_ = (_e3600_ == 0u);
                                                        }
                                                        let _e3604_ = phi_7850_;
                                                        let _e3607_ = bitcast<u32>((((_e186_.y * _e744_.member_1_.y) + (_e172_.y * _e3564_.y)) + (_e179_.y * _e3584_.y)));
                                                        let _e3608_ = (_e3607_ & 2139095040u);
                                                        if (_e3608_ == 2139095040u) {
                                                            phi_7866_ = true;
                                                        } else {
                                                            phi_7866_ = (_e3608_ == 0u);
                                                        }
                                                        let _e3612_ = phi_7866_;
                                                        let _e3615_ = bitcast<u32>((((_e186_.z * _e744_.member_1_.z) + (_e172_.z * _e3568_.z)) + (_e179_.z * _e3588_.z)));
                                                        let _e3616_ = (_e3615_ & 2139095040u);
                                                        if (_e3616_ == 2139095040u) {
                                                            phi_7882_ = true;
                                                        } else {
                                                            phi_7882_ = (_e3616_ == 0u);
                                                        }
                                                        let _e3620_ = phi_7882_;
                                                        let _e3623_ = bitcast<u32>((((_e186_.w * _e744_.member_1_.w) + (_e172_.w * _e3572_.w)) + (_e179_.w * _e3592_.w)));
                                                        let _e3624_ = (_e3623_ & 2139095040u);
                                                        if (_e3624_ == 2139095040u) {
                                                            phi_7898_ = true;
                                                        } else {
                                                            phi_7898_ = (_e3624_ == 0u);
                                                        }
                                                        let _e3628_ = phi_7898_;
                                                        let _e3631_ = bitcast<u32>(_e3525_);
                                                        let _e3632_ = (_e3631_ & 2139095040u);
                                                        if (_e3632_ == 2139095040u) {
                                                            phi_7914_ = true;
                                                        } else {
                                                            phi_7914_ = (_e3632_ == 0u);
                                                        }
                                                        let _e3636_ = phi_7914_;
                                                        let _e3638_ = bitcast<f32>(select(_e3631_, 0u, _e3636_));
                                                        let _e3639_ = bitcast<u32>(_e3533_);
                                                        let _e3640_ = (_e3639_ & 2139095040u);
                                                        if (_e3640_ == 2139095040u) {
                                                            phi_7930_ = true;
                                                        } else {
                                                            phi_7930_ = (_e3640_ == 0u);
                                                        }
                                                        let _e3644_ = phi_7930_;
                                                        let _e3646_ = bitcast<f32>(select(_e3639_, 0u, _e3644_));
                                                        let _e3647_ = bitcast<u32>(_e3541_);
                                                        let _e3648_ = (_e3647_ & 2139095040u);
                                                        if (_e3648_ == 2139095040u) {
                                                            phi_7946_ = true;
                                                        } else {
                                                            phi_7946_ = (_e3648_ == 0u);
                                                        }
                                                        let _e3652_ = phi_7946_;
                                                        let _e3654_ = bitcast<f32>(select(_e3647_, 0u, _e3652_));
                                                        let _e3655_ = bitcast<u32>(_e3549_);
                                                        let _e3656_ = (_e3655_ & 2139095040u);
                                                        if (_e3656_ == 2139095040u) {
                                                            phi_7962_ = true;
                                                        } else {
                                                            phi_7962_ = (_e3656_ == 0u);
                                                        }
                                                        let _e3660_ = phi_7962_;
                                                        let _e3662_ = bitcast<f32>(select(_e3655_, 0u, _e3660_));
                                                        let _e3707_ = bitcast<u32>((((_e193_.x * _e3638_) + (_e200_.x * _e3646_)) + ((_e207_.x * _e3654_) + (_e214_.x * _e3662_))));
                                                        let _e3708_ = (_e3707_ & 2139095040u);
                                                        if (_e3708_ == 2139095040u) {
                                                            phi_8022_ = true;
                                                        } else {
                                                            phi_8022_ = (_e3708_ == 0u);
                                                        }
                                                        let _e3712_ = phi_8022_;
                                                        let _e3714_ = bitcast<f32>(select(_e3707_, 0u, _e3712_));
                                                        let _e3715_ = bitcast<u32>((((_e193_.y * _e3638_) + (_e200_.y * _e3646_)) + ((_e207_.y * _e3654_) + (_e214_.y * _e3662_))));
                                                        let _e3716_ = (_e3715_ & 2139095040u);
                                                        if (_e3716_ == 2139095040u) {
                                                            phi_8038_ = true;
                                                        } else {
                                                            phi_8038_ = (_e3716_ == 0u);
                                                        }
                                                        let _e3720_ = phi_8038_;
                                                        let _e3722_ = bitcast<f32>(select(_e3715_, 0u, _e3720_));
                                                        let _e3723_ = bitcast<u32>((((_e193_.z * _e3638_) + (_e200_.z * _e3646_)) + ((_e207_.z * _e3654_) + (_e214_.z * _e3662_))));
                                                        let _e3724_ = (_e3723_ & 2139095040u);
                                                        if (_e3724_ == 2139095040u) {
                                                            phi_8054_ = true;
                                                        } else {
                                                            phi_8054_ = (_e3724_ == 0u);
                                                        }
                                                        let _e3728_ = phi_8054_;
                                                        let _e3730_ = bitcast<f32>(select(_e3723_, 0u, _e3728_));
                                                        let _e3731_ = bitcast<u32>((((_e193_.w * _e3638_) + (_e200_.w * _e3646_)) + ((_e207_.w * _e3654_) + (_e214_.w * _e3662_))));
                                                        let _e3732_ = (_e3731_ & 2139095040u);
                                                        if (_e3732_ == 2139095040u) {
                                                            phi_8070_ = true;
                                                        } else {
                                                            phi_8070_ = (_e3732_ == 0u);
                                                        }
                                                        let _e3736_ = phi_8070_;
                                                        let _e3738_ = bitcast<f32>(select(_e3731_, 0u, _e3736_));
                                                        let _e3740_ = bitcast<u32>(bitcast<f32>(select(_e3599_, 0u, _e3604_)));
                                                        let _e3741_ = (_e3740_ & 2139095040u);
                                                        if (_e3741_ == 2139095040u) {
                                                            phi_8087_ = true;
                                                        } else {
                                                            phi_8087_ = (_e3741_ == 0u);
                                                        }
                                                        let _e3745_ = phi_8087_;
                                                        let _e3747_ = bitcast<f32>(select(_e3740_, 0u, _e3745_));
                                                        let _e3748_ = bitcast<u32>(bitcast<f32>(select(_e3607_, 0u, _e3612_)));
                                                        let _e3749_ = (_e3748_ & 2139095040u);
                                                        if (_e3749_ == 2139095040u) {
                                                            phi_8103_ = true;
                                                        } else {
                                                            phi_8103_ = (_e3749_ == 0u);
                                                        }
                                                        let _e3753_ = phi_8103_;
                                                        let _e3755_ = bitcast<f32>(select(_e3748_, 0u, _e3753_));
                                                        let _e3756_ = bitcast<u32>(bitcast<f32>(select(_e3615_, 0u, _e3620_)));
                                                        let _e3757_ = (_e3756_ & 2139095040u);
                                                        if (_e3757_ == 2139095040u) {
                                                            phi_8119_ = true;
                                                        } else {
                                                            phi_8119_ = (_e3757_ == 0u);
                                                        }
                                                        let _e3761_ = phi_8119_;
                                                        let _e3763_ = bitcast<f32>(select(_e3756_, 0u, _e3761_));
                                                        let _e3764_ = bitcast<u32>(bitcast<f32>(select(_e3623_, 0u, _e3628_)));
                                                        let _e3765_ = (_e3764_ & 2139095040u);
                                                        if (_e3765_ == 2139095040u) {
                                                            phi_8135_ = true;
                                                        } else {
                                                            phi_8135_ = (_e3765_ == 0u);
                                                        }
                                                        let _e3769_ = phi_8135_;
                                                        let _e3771_ = bitcast<f32>(select(_e3764_, 0u, _e3769_));
                                                        let _e3800_ = bitcast<u32>((((_e193_.x * _e3747_) + (_e200_.x * _e3755_)) + ((_e207_.x * _e3763_) + (_e214_.x * _e3771_))));
                                                        let _e3801_ = (_e3800_ & 2139095040u);
                                                        if (_e3801_ == 2139095040u) {
                                                            phi_8195_ = true;
                                                        } else {
                                                            phi_8195_ = (_e3801_ == 0u);
                                                        }
                                                        let _e3805_ = phi_8195_;
                                                        let _e3807_ = bitcast<f32>(select(_e3800_, 0u, _e3805_));
                                                        let _e3808_ = bitcast<u32>((((_e193_.y * _e3747_) + (_e200_.y * _e3755_)) + ((_e207_.y * _e3763_) + (_e214_.y * _e3771_))));
                                                        let _e3809_ = (_e3808_ & 2139095040u);
                                                        if (_e3809_ == 2139095040u) {
                                                            phi_8211_ = true;
                                                        } else {
                                                            phi_8211_ = (_e3809_ == 0u);
                                                        }
                                                        let _e3813_ = phi_8211_;
                                                        let _e3815_ = bitcast<f32>(select(_e3808_, 0u, _e3813_));
                                                        let _e3816_ = bitcast<u32>((((_e193_.z * _e3747_) + (_e200_.z * _e3755_)) + ((_e207_.z * _e3763_) + (_e214_.z * _e3771_))));
                                                        let _e3817_ = (_e3816_ & 2139095040u);
                                                        if (_e3817_ == 2139095040u) {
                                                            phi_8227_ = true;
                                                        } else {
                                                            phi_8227_ = (_e3817_ == 0u);
                                                        }
                                                        let _e3821_ = phi_8227_;
                                                        let _e3823_ = bitcast<f32>(select(_e3816_, 0u, _e3821_));
                                                        let _e3824_ = bitcast<u32>((((_e193_.w * _e3747_) + (_e200_.w * _e3755_)) + ((_e207_.w * _e3763_) + (_e214_.w * _e3771_))));
                                                        let _e3825_ = (_e3824_ & 2139095040u);
                                                        if (_e3825_ == 2139095040u) {
                                                            phi_8243_ = true;
                                                        } else {
                                                            phi_8243_ = (_e3825_ == 0u);
                                                        }
                                                        let _e3829_ = phi_8243_;
                                                        let _e3831_ = bitcast<f32>(select(_e3824_, 0u, _e3829_));
                                                        let _e3833_ = bitcast<u32>(_e221_.x);
                                                        let _e3834_ = (_e3833_ & 2139095040u);
                                                        let _e3835_ = (_e3834_ == 2139095040u);
                                                        if _e3835_ {
                                                            if ((_e3833_ & 2147483647u) > 2139095040u) {
                                                                phi_8315_ = 0f;
                                                            } else {
                                                                if ((_e3833_ & 2147483648u) == 0u) {
                                                                    phi_8314_ = 2f;
                                                                } else {
                                                                    phi_8314_ = 0f;
                                                                }
                                                                let _e3852_ = phi_8314_;
                                                                phi_8315_ = _e3852_;
                                                            }
                                                            let _e3854_ = phi_8315_;
                                                            phi_8374_ = _e3854_;
                                                        } else {
                                                            if (_e221_.x < 0f) {
                                                                phi_8373_ = 0f;
                                                            } else {
                                                                if (_e221_.x > 2f) {
                                                                    phi_8372_ = 2f;
                                                                } else {
                                                                    if _e3835_ {
                                                                        phi_8366_ = true;
                                                                    } else {
                                                                        phi_8366_ = (_e3834_ == 0u);
                                                                    }
                                                                    let _e3840_ = phi_8366_;
                                                                    phi_8372_ = bitcast<f32>(select(_e3833_, 0u, _e3840_));
                                                                }
                                                                let _e3844_ = phi_8372_;
                                                                phi_8373_ = _e3844_;
                                                            }
                                                            let _e3846_ = phi_8373_;
                                                            phi_8374_ = _e3846_;
                                                        }
                                                        let _e3856_ = phi_8374_;
                                                        if (_e3856_ <= 0f) {
                                                            phi_8543_ = type_20_(vec4<f32>(_e3714_, _e3722_, _e3730_, _e3738_), vec4<f32>(_e3807_, _e3815_, _e3823_, _e3831_));
                                                        } else {
                                                            let _e3862_ = ((_e3714_ + _e3807_) * 0.5f);
                                                            let _e3863_ = ((_e3722_ + _e3815_) * 0.5f);
                                                            let _e3864_ = ((_e3730_ + _e3823_) * 0.5f);
                                                            let _e3865_ = ((_e3738_ + _e3831_) * 0.5f);
                                                            let _e3878_ = bitcast<u32>((_e3714_ + ((_e3862_ - _e3714_) * _e3856_)));
                                                            let _e3879_ = (_e3878_ & 2139095040u);
                                                            if (_e3879_ == 2139095040u) {
                                                                phi_8410_ = true;
                                                            } else {
                                                                phi_8410_ = (_e3879_ == 0u);
                                                            }
                                                            let _e3883_ = phi_8410_;
                                                            let _e3886_ = bitcast<u32>((_e3722_ + ((_e3863_ - _e3722_) * _e3856_)));
                                                            let _e3887_ = (_e3886_ & 2139095040u);
                                                            if (_e3887_ == 2139095040u) {
                                                                phi_8426_ = true;
                                                            } else {
                                                                phi_8426_ = (_e3887_ == 0u);
                                                            }
                                                            let _e3891_ = phi_8426_;
                                                            let _e3894_ = bitcast<u32>((_e3730_ + ((_e3864_ - _e3730_) * _e3856_)));
                                                            let _e3895_ = (_e3894_ & 2139095040u);
                                                            if (_e3895_ == 2139095040u) {
                                                                phi_8442_ = true;
                                                            } else {
                                                                phi_8442_ = (_e3895_ == 0u);
                                                            }
                                                            let _e3899_ = phi_8442_;
                                                            let _e3902_ = bitcast<u32>((_e3738_ + ((_e3865_ - _e3738_) * _e3856_)));
                                                            let _e3903_ = (_e3902_ & 2139095040u);
                                                            if (_e3903_ == 2139095040u) {
                                                                phi_8458_ = true;
                                                            } else {
                                                                phi_8458_ = (_e3903_ == 0u);
                                                            }
                                                            let _e3907_ = phi_8458_;
                                                            let _e3923_ = bitcast<u32>((_e3807_ + ((_e3862_ - _e3807_) * _e3856_)));
                                                            let _e3924_ = (_e3923_ & 2139095040u);
                                                            if (_e3924_ == 2139095040u) {
                                                                phi_8487_ = true;
                                                            } else {
                                                                phi_8487_ = (_e3924_ == 0u);
                                                            }
                                                            let _e3928_ = phi_8487_;
                                                            let _e3931_ = bitcast<u32>((_e3815_ + ((_e3863_ - _e3815_) * _e3856_)));
                                                            let _e3932_ = (_e3931_ & 2139095040u);
                                                            if (_e3932_ == 2139095040u) {
                                                                phi_8503_ = true;
                                                            } else {
                                                                phi_8503_ = (_e3932_ == 0u);
                                                            }
                                                            let _e3936_ = phi_8503_;
                                                            let _e3939_ = bitcast<u32>((_e3823_ + ((_e3864_ - _e3823_) * _e3856_)));
                                                            let _e3940_ = (_e3939_ & 2139095040u);
                                                            if (_e3940_ == 2139095040u) {
                                                                phi_8519_ = true;
                                                            } else {
                                                                phi_8519_ = (_e3940_ == 0u);
                                                            }
                                                            let _e3944_ = phi_8519_;
                                                            let _e3947_ = bitcast<u32>((_e3831_ + ((_e3865_ - _e3831_) * _e3856_)));
                                                            let _e3948_ = (_e3947_ & 2139095040u);
                                                            if (_e3948_ == 2139095040u) {
                                                                phi_8535_ = true;
                                                            } else {
                                                                phi_8535_ = (_e3948_ == 0u);
                                                            }
                                                            let _e3952_ = phi_8535_;
                                                            phi_8543_ = type_20_(vec4<f32>(bitcast<f32>(select(_e3878_, 0u, _e3883_)), bitcast<f32>(select(_e3886_, 0u, _e3891_)), bitcast<f32>(select(_e3894_, 0u, _e3899_)), bitcast<f32>(select(_e3902_, 0u, _e3907_))), vec4<f32>(bitcast<f32>(select(_e3923_, 0u, _e3928_)), bitcast<f32>(select(_e3931_, 0u, _e3936_)), bitcast<f32>(select(_e3939_, 0u, _e3944_)), bitcast<f32>(select(_e3947_, 0u, _e3952_))));
                                                        }
                                                        let _e3959_ = phi_8543_;
                                                        let _e3962_ = (_e3550_ < _e91_);
                                                        if _e3962_ {
                                                            if _e3962_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3550_] = _e3959_.member;
                                                        }
                                                        let _e3965_ = (_e3550_ + 1u);
                                                        let _e3966_ = (_e3965_ < _e91_);
                                                        if _e3966_ {
                                                            if _e3966_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3965_] = _e3959_.member_1_;
                                                        }
                                                    }
                                                    if ((_e118_ & 2u) != 0u) {
                                                        let _e4081_ = (_e482_ * _e129_);
                                                        let _e4082_ = (_e4081_ < _e93_);
                                                        if _e4082_ {
                                                            if _e4082_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e4086_ = local_16_;
                                                            aux_outputs.member[_e4081_] = _e4086_;
                                                        }
                                                        let _e4087_ = (_e4081_ + 1u);
                                                        let _e4088_ = (_e4087_ < _e93_);
                                                        if _e4088_ {
                                                            if _e4088_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e4092_ = local_17_;
                                                            aux_outputs.member[_e4087_] = _e4092_;
                                                        }
                                                        let _e4093_ = (_e4081_ + 2u);
                                                        let _e4094_ = (_e4093_ < _e93_);
                                                        if _e4094_ {
                                                            if _e4094_ {
                                                            } else {
                                                                phi_9683_ = true;
                                                                break;
                                                            }
                                                            let _e4098_ = local_18_;
                                                            aux_outputs.member[_e4093_] = _e4098_;
                                                        }
                                                        if _e120_ {
                                                        } else {
                                                            let _e4099_ = (_e4081_ + 3u);
                                                            let _e4100_ = (_e4099_ < _e93_);
                                                            if _e4100_ {
                                                                if _e4100_ {
                                                                } else {
                                                                    phi_9683_ = true;
                                                                    break;
                                                                }
                                                                let _e4104_ = local_19_;
                                                                aux_outputs.member[_e4099_] = _e4104_;
                                                            }
                                                            let _e4105_ = (_e4081_ + 4u);
                                                            let _e4106_ = (_e4105_ < _e93_);
                                                            if _e4106_ {
                                                                if _e4106_ {
                                                                } else {
                                                                    phi_9683_ = true;
                                                                    break;
                                                                }
                                                                let _e4110_ = local_20_;
                                                                aux_outputs.member[_e4105_] = _e4110_;
                                                            }
                                                            let _e4111_ = (_e4081_ + 5u);
                                                            let _e4112_ = (_e4111_ < _e93_);
                                                            if _e4112_ {
                                                                if _e4112_ {
                                                                } else {
                                                                    phi_9683_ = true;
                                                                    break;
                                                                }
                                                                let _e4116_ = local_21_;
                                                                aux_outputs.member[_e4111_] = _e4116_;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            phi_9685_ = _e3456_;
                                            let _e6132_ = local_51_;
                                            phi_8639_ = _e6132_;
                                            let _e6137_ = local_53_;
                                            phi_8640_ = _e6137_;
                                            let _e6142_ = local_55_;
                                            phi_8641_ = _e6142_;
                                            let _e6147_ = local_57_;
                                            phi_8642_ = _e6147_;
                                        }
                                        let _e5210_ = phi_9685_;
                                        let _e5212_ = phi_8639_;
                                        let _e5214_ = phi_8640_;
                                        let _e5216_ = phi_8641_;
                                        let _e5218_ = phi_8642_;
                                        phi_9684_ = _e5210_;
                                        phi_445_ = _e5212_;
                                        phi_448_ = _e5214_;
                                        phi_450_ = _e5216_;
                                        phi_452_ = _e5218_;
                                        phi_454_ = (_e295_ + 1u);
                                    } else {
                                        phi_9684_ = _e285_;
                                        phi_445_ = vec4<f32>();
                                        phi_448_ = vec4<f32>();
                                        phi_450_ = vec4<f32>();
                                        phi_452_ = vec4<f32>();
                                        phi_454_ = u32();
                                    }
                                    let _e5221_ = phi_9684_;
                                    let _e5223_ = phi_445_;
                                    let _e5225_ = phi_448_;
                                    let _e5227_ = phi_450_;
                                    let _e5229_ = phi_452_;
                                    let _e5231_ = phi_454_;
                                    phi_9137_ = _e5221_;
                                    phi_444_ = _e5223_;
                                    phi_447_ = _e5225_;
                                    phi_449_ = _e5227_;
                                    phi_451_ = _e5229_;
                                    phi_453_ = _e5231_;
                                    phi_9683_ = _e5221_;
                                    if !(_e296_) {
                                        break;
                                    }
                                }
                                let _e5234_ = phi_9683_;
                                if _e5234_ {
                                    break;
                                }
                                if (_e95_ == 0u) {
                                    let _e5237_ = (_e239_ + (_e254_ * 4u));
                                    let _e5239_ = local_34_;
                                    let _e5241_ = bitcast<u32>(_e5239_.x);
                                    let _e5242_ = (_e5241_ & 2139095040u);
                                    if (_e5242_ == 2139095040u) {
                                        phi_8661_ = true;
                                    } else {
                                        phi_8661_ = (_e5242_ == 0u);
                                    }
                                    let _e5246_ = phi_8661_;
                                    let _e5250_ = local_35_;
                                    let _e5252_ = bitcast<u32>(_e5250_.y);
                                    let _e5253_ = (_e5252_ & 2139095040u);
                                    if (_e5253_ == 2139095040u) {
                                        phi_8678_ = true;
                                    } else {
                                        phi_8678_ = (_e5253_ == 0u);
                                    }
                                    let _e5257_ = phi_8678_;
                                    let _e5261_ = local_36_;
                                    let _e5263_ = bitcast<u32>(_e5261_.z);
                                    let _e5264_ = (_e5263_ & 2139095040u);
                                    if (_e5264_ == 2139095040u) {
                                        phi_8695_ = true;
                                    } else {
                                        phi_8695_ = (_e5264_ == 0u);
                                    }
                                    let _e5268_ = phi_8695_;
                                    let _e5272_ = local_37_;
                                    let _e5274_ = bitcast<u32>(_e5272_.w);
                                    let _e5275_ = (_e5274_ & 2139095040u);
                                    if (_e5275_ == 2139095040u) {
                                        phi_8712_ = true;
                                    } else {
                                        phi_8712_ = (_e5275_ == 0u);
                                    }
                                    let _e5279_ = phi_8712_;
                                    let _e5283_ = (_e5237_ < _e89_);
                                    if _e5283_ {
                                        if _e5283_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e5237_] = vec4<f32>(bitcast<f32>(select(_e5241_, 0u, _e5246_)), bitcast<f32>(select(_e5252_, 0u, _e5257_)), bitcast<f32>(select(_e5263_, 0u, _e5268_)), bitcast<f32>(select(_e5274_, 0u, _e5279_)));
                                    }
                                    let _e5286_ = (_e5237_ + 1u);
                                    let _e5288_ = local_38_;
                                    let _e5290_ = bitcast<u32>(_e5288_.x);
                                    let _e5291_ = (_e5290_ & 2139095040u);
                                    if (_e5291_ == 2139095040u) {
                                        phi_8741_ = true;
                                    } else {
                                        phi_8741_ = (_e5291_ == 0u);
                                    }
                                    let _e5295_ = phi_8741_;
                                    let _e5299_ = local_39_;
                                    let _e5301_ = bitcast<u32>(_e5299_.y);
                                    let _e5302_ = (_e5301_ & 2139095040u);
                                    if (_e5302_ == 2139095040u) {
                                        phi_8758_ = true;
                                    } else {
                                        phi_8758_ = (_e5302_ == 0u);
                                    }
                                    let _e5306_ = phi_8758_;
                                    let _e5310_ = local_40_;
                                    let _e5312_ = bitcast<u32>(_e5310_.z);
                                    let _e5313_ = (_e5312_ & 2139095040u);
                                    if (_e5313_ == 2139095040u) {
                                        phi_8775_ = true;
                                    } else {
                                        phi_8775_ = (_e5313_ == 0u);
                                    }
                                    let _e5317_ = phi_8775_;
                                    let _e5321_ = local_41_;
                                    let _e5323_ = bitcast<u32>(_e5321_.w);
                                    let _e5324_ = (_e5323_ & 2139095040u);
                                    if (_e5324_ == 2139095040u) {
                                        phi_8792_ = true;
                                    } else {
                                        phi_8792_ = (_e5324_ == 0u);
                                    }
                                    let _e5328_ = phi_8792_;
                                    let _e5332_ = (_e5286_ < _e89_);
                                    if _e5332_ {
                                        if _e5332_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e5286_] = vec4<f32>(bitcast<f32>(select(_e5290_, 0u, _e5295_)), bitcast<f32>(select(_e5301_, 0u, _e5306_)), bitcast<f32>(select(_e5312_, 0u, _e5317_)), bitcast<f32>(select(_e5323_, 0u, _e5328_)));
                                    }
                                    if _e120_ {
                                        let _e5433_ = (_e5237_ + 2u);
                                        let _e5434_ = (_e5433_ < _e89_);
                                        if _e5434_ {
                                            if _e5434_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5433_] = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e5437_ = (_e5237_ + 3u);
                                        let _e5438_ = (_e5437_ < _e89_);
                                        if _e5438_ {
                                            if _e5438_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5437_] = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                    } else {
                                        let _e5335_ = (_e5237_ + 2u);
                                        let _e5337_ = local_42_;
                                        let _e5339_ = bitcast<u32>(_e5337_.x);
                                        let _e5340_ = (_e5339_ & 2139095040u);
                                        if (_e5340_ == 2139095040u) {
                                            phi_8846_ = true;
                                        } else {
                                            phi_8846_ = (_e5340_ == 0u);
                                        }
                                        let _e5344_ = phi_8846_;
                                        let _e5348_ = local_43_;
                                        let _e5350_ = bitcast<u32>(_e5348_.y);
                                        let _e5351_ = (_e5350_ & 2139095040u);
                                        if (_e5351_ == 2139095040u) {
                                            phi_8863_ = true;
                                        } else {
                                            phi_8863_ = (_e5351_ == 0u);
                                        }
                                        let _e5355_ = phi_8863_;
                                        let _e5359_ = local_44_;
                                        let _e5361_ = bitcast<u32>(_e5359_.z);
                                        let _e5362_ = (_e5361_ & 2139095040u);
                                        if (_e5362_ == 2139095040u) {
                                            phi_8880_ = true;
                                        } else {
                                            phi_8880_ = (_e5362_ == 0u);
                                        }
                                        let _e5366_ = phi_8880_;
                                        let _e5370_ = local_45_;
                                        let _e5372_ = bitcast<u32>(_e5370_.w);
                                        let _e5373_ = (_e5372_ & 2139095040u);
                                        if (_e5373_ == 2139095040u) {
                                            phi_8897_ = true;
                                        } else {
                                            phi_8897_ = (_e5373_ == 0u);
                                        }
                                        let _e5377_ = phi_8897_;
                                        let _e5381_ = (_e5335_ < _e89_);
                                        if _e5381_ {
                                            if _e5381_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5335_] = vec4<f32>(bitcast<f32>(select(_e5339_, 0u, _e5344_)), bitcast<f32>(select(_e5350_, 0u, _e5355_)), bitcast<f32>(select(_e5361_, 0u, _e5366_)), bitcast<f32>(select(_e5372_, 0u, _e5377_)));
                                        }
                                        let _e5384_ = (_e5237_ + 3u);
                                        let _e5386_ = local_46_;
                                        let _e5388_ = bitcast<u32>(_e5386_.x);
                                        let _e5389_ = (_e5388_ & 2139095040u);
                                        if (_e5389_ == 2139095040u) {
                                            phi_8926_ = true;
                                        } else {
                                            phi_8926_ = (_e5389_ == 0u);
                                        }
                                        let _e5393_ = phi_8926_;
                                        let _e5397_ = local_47_;
                                        let _e5399_ = bitcast<u32>(_e5397_.y);
                                        let _e5400_ = (_e5399_ & 2139095040u);
                                        if (_e5400_ == 2139095040u) {
                                            phi_8943_ = true;
                                        } else {
                                            phi_8943_ = (_e5400_ == 0u);
                                        }
                                        let _e5404_ = phi_8943_;
                                        let _e5408_ = local_48_;
                                        let _e5410_ = bitcast<u32>(_e5408_.z);
                                        let _e5411_ = (_e5410_ & 2139095040u);
                                        if (_e5411_ == 2139095040u) {
                                            phi_8960_ = true;
                                        } else {
                                            phi_8960_ = (_e5411_ == 0u);
                                        }
                                        let _e5415_ = phi_8960_;
                                        let _e5419_ = local_49_;
                                        let _e5421_ = bitcast<u32>(_e5419_.w);
                                        let _e5422_ = (_e5421_ & 2139095040u);
                                        if (_e5422_ == 2139095040u) {
                                            phi_8977_ = true;
                                        } else {
                                            phi_8977_ = (_e5422_ == 0u);
                                        }
                                        let _e5426_ = phi_8977_;
                                        let _e5430_ = (_e5384_ < _e89_);
                                        if _e5430_ {
                                            if _e5430_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5384_] = vec4<f32>(bitcast<f32>(select(_e5388_, 0u, _e5393_)), bitcast<f32>(select(_e5399_, 0u, _e5404_)), bitcast<f32>(select(_e5410_, 0u, _e5415_)), bitcast<f32>(select(_e5421_, 0u, _e5426_)));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn strip_lm_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
