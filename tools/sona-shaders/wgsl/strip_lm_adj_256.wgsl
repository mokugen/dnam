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

struct type_19_ {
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

struct type_22_ {
    member: array<vec4<f32>, 4>,
    member_1_: vec4<f32>,
    member_2_: vec4<f32>,
    member_3_: f32,
}

struct type_23_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
    member_6_: f32,
    member_7_: f32,
}

struct type_24_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
    member_2_: vec4<f32>,
    member_3_: vec4<f32>,
    member_4_: vec4<f32>,
    member_5_: vec4<f32>,
    member_6_: vec4<f32>,
    member_7_: vec4<f32>,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(4) 
var<storage> tile_checkpoints: type_6_;
@group(0) @binding(5) 
var<storage> upstream_adjs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> downstream_adjs: type_6_;
@group(0) @binding(7) 
var<storage, read_write> param_grads: type_6_;
@group(0) @binding(8) 
var<storage, read_write> tile_adj_boundaries: type_6_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_6_;
@group(0) @binding(3) 
var<storage> stage_params: type_6_;
var<workgroup> scan_scratch: array<f32, 1024>;

fn function_() {
    var phi_1282_: vec4<f32>;
    var phi_1295_: vec4<f32>;
    var phi_1308_: vec4<f32>;
    var phi_1321_: vec4<f32>;
    var phi_1334_: vec4<f32>;
    var phi_1347_: vec4<f32>;
    var phi_1360_: vec4<f32>;
    var phi_1373_: vec4<f32>;
    var phi_1386_: vec4<f32>;
    var phi_1399_: vec4<f32>;
    var phi_1412_: vec4<f32>;
    var phi_1425_: vec4<f32>;
    var phi_1438_: vec4<f32>;
    var phi_1452_: vec4<f32>;
    var phi_1465_: vec4<f32>;
    var phi_1478_: vec4<f32>;
    var phi_1491_: vec4<f32>;
    var phi_1504_: vec4<f32>;
    var phi_1517_: vec4<f32>;
    var phi_1567_: u32;
    var phi_2094_: vec4<f32>;
    var phi_2106_: bool;
    var phi_2123_: bool;
    var phi_2140_: bool;
    var phi_2157_: bool;
    var phi_2179_: vec4<f32>;
    var phi_2191_: bool;
    var phi_2208_: bool;
    var phi_2225_: bool;
    var phi_2242_: bool;
    var phi_2249_: vec4<f32>;
    var phi_1592_: vec4<f32>;
    var phi_1608_: vec4<f32>;
    var phi_1609_: vec4<f32>;
    var phi_1773_: bool;
    var phi_1790_: bool;
    var phi_1807_: bool;
    var phi_1824_: bool;
    var phi_1841_: bool;
    var phi_1858_: bool;
    var phi_1954_: bool;
    var phi_1970_: bool;
    var phi_1986_: bool;
    var phi_2002_: bool;
    var phi_2023_: bool;
    var phi_2039_: bool;
    var phi_2055_: bool;
    var phi_2071_: bool;
    var phi_1624_: bool;
    var phi_1641_: bool;
    var phi_1658_: bool;
    var phi_1706_: bool;
    var phi_1722_: bool;
    var phi_1738_: bool;
    var phi_1754_: bool;
    var phi_2079_: type_20_;
    var phi_2250_: vec4<f32>;
    var phi_2251_: vec4<f32>;
    var phi_2252_: vec4<f32>;
    var phi_2253_: vec4<f32>;
    var phi_2254_: vec4<f32>;
    var phi_2255_: vec4<f32>;
    var phi_2256_: vec4<f32>;
    var phi_2257_: vec4<f32>;
    var phi_2304_: vec4<f32>;
    var phi_2317_: vec4<f32>;
    var phi_2330_: vec4<f32>;
    var phi_2343_: vec4<f32>;
    var phi_2279_: vec4<f32>;
    var phi_2292_: vec4<f32>;
    var phi_2344_: vec4<f32>;
    var phi_2345_: vec4<f32>;
    var phi_2346_: vec4<f32>;
    var phi_2347_: vec4<f32>;
    var phi_2348_: vec4<f32>;
    var phi_2349_: vec4<f32>;
    var phi_2350_: vec4<f32>;
    var phi_2351_: vec4<f32>;
    var phi_2353_: vec4<f32>;
    var phi_2354_: vec4<f32>;
    var phi_2355_: vec4<f32>;
    var phi_2356_: vec4<f32>;
    var phi_2357_: bool;
    var phi_2380_: vec4<f32>;
    var phi_2393_: vec4<f32>;
    var phi_2406_: vec4<f32>;
    var phi_2419_: vec4<f32>;
    var phi_18782_: bool;
    var phi_2421_: vec4<f32>;
    var phi_2424_: vec4<f32>;
    var phi_2426_: vec4<f32>;
    var phi_2428_: vec4<f32>;
    var phi_2430_: vec4<f32>;
    var phi_2432_: vec4<f32>;
    var phi_2434_: vec4<f32>;
    var phi_2436_: vec4<f32>;
    var phi_2438_: u32;
    var phi_2456_: f32;
    var phi_2573_: bool;
    var phi_2579_: f32;
    var phi_2580_: f32;
    var phi_2521_: f32;
    var phi_2522_: f32;
    var phi_2581_: f32;
    var phi_2592_: f32;
    var phi_2709_: bool;
    var phi_2715_: f32;
    var phi_2716_: f32;
    var phi_2657_: f32;
    var phi_2658_: f32;
    var phi_2717_: f32;
    var phi_2728_: f32;
    var phi_2846_: bool;
    var phi_2852_: f32;
    var phi_2853_: f32;
    var phi_2794_: f32;
    var phi_2795_: f32;
    var phi_2854_: f32;
    var phi_2865_: f32;
    var phi_2983_: bool;
    var phi_2989_: f32;
    var phi_2990_: f32;
    var phi_2931_: f32;
    var phi_2932_: f32;
    var phi_2991_: f32;
    var phi_3002_: f32;
    var phi_3119_: bool;
    var phi_3125_: f32;
    var phi_3126_: f32;
    var phi_3067_: f32;
    var phi_3068_: f32;
    var phi_3127_: f32;
    var phi_3141_: f32;
    var phi_3142_: f32;
    var phi_3159_: f32;
    var phi_3160_: f32;
    var phi_3161_: f32;
    var phi_3179_: bool;
    var phi_3181_: bool;
    var phi_3182_: bool;
    var phi_3200_: f32;
    var phi_3211_: f32;
    var phi_3329_: bool;
    var phi_3335_: f32;
    var phi_3336_: f32;
    var phi_3277_: f32;
    var phi_3278_: f32;
    var phi_3337_: f32;
    var phi_3455_: bool;
    var phi_3461_: f32;
    var phi_3462_: f32;
    var phi_3403_: f32;
    var phi_3404_: f32;
    var phi_3463_: f32;
    var phi_3622_: bool;
    var phi_3628_: f32;
    var phi_3629_: f32;
    var phi_3570_: f32;
    var phi_3571_: f32;
    var phi_3630_: f32;
    var phi_3758_: bool;
    var phi_3764_: f32;
    var phi_3765_: f32;
    var phi_3706_: f32;
    var phi_3707_: f32;
    var phi_3766_: f32;
    var phi_3796_: type_19_;
    var phi_3807_: f32;
    var phi_3818_: f32;
    var phi_3964_: type_19_;
    var phi_3965_: type_19_;
    var phi_4071_: type_19_;
    var phi_4073_: u32;
    var phi_4076_: type_19_;
    var phi_4176_: type_19_;
    var phi_4178_: type_19_;
    var phi_4179_: bool;
    var phi_4183_: type_19_;
    var phi_4236_: type_19_;
    var phi_4074_: u32;
    var phi_4077_: type_19_;
    var phi_18714_: bool;
    var phi_4300_: array<f32, 2>;
    var phi_4323_: array<f32, 2>;
    var phi_4333_: u32;
    var phi_4334_: u32;
    var phi_4377_: bool;
    var phi_4394_: bool;
    var phi_4416_: vec4<f32>;
    var phi_4428_: vec4<f32>;
    var phi_4448_: bool;
    var phi_4464_: vec4<f32>;
    var phi_4481_: bool;
    var phi_4497_: vec4<f32>;
    var phi_4498_: vec4<f32>;
    var phi_4499_: vec4<f32>;
    var phi_4513_: f32;
    var phi_4524_: f32;
    var phi_4642_: bool;
    var phi_4648_: f32;
    var phi_4649_: f32;
    var phi_4590_: f32;
    var phi_4591_: f32;
    var phi_4650_: f32;
    var phi_4768_: bool;
    var phi_4774_: f32;
    var phi_4775_: f32;
    var phi_4716_: f32;
    var phi_4717_: f32;
    var phi_4776_: f32;
    var phi_4935_: bool;
    var phi_4941_: f32;
    var phi_4942_: f32;
    var phi_4883_: f32;
    var phi_4884_: f32;
    var phi_4943_: f32;
    var phi_5071_: bool;
    var phi_5077_: f32;
    var phi_5078_: f32;
    var phi_5019_: f32;
    var phi_5020_: f32;
    var phi_5079_: f32;
    var phi_5109_: type_19_;
    var phi_5120_: f32;
    var phi_5131_: f32;
    var phi_5277_: type_19_;
    var phi_5278_: type_19_;
    var phi_5384_: type_19_;
    var phi_5386_: u32;
    var phi_5389_: type_19_;
    var phi_5489_: type_19_;
    var phi_5491_: type_19_;
    var phi_5492_: bool;
    var phi_5496_: type_19_;
    var phi_5549_: type_19_;
    var phi_5387_: u32;
    var phi_5390_: type_19_;
    var phi_19007_: bool;
    var phi_5613_: array<f32, 2>;
    var phi_5636_: array<f32, 2>;
    var phi_5646_: u32;
    var phi_5647_: u32;
    var phi_5690_: bool;
    var phi_5707_: bool;
    var phi_5729_: vec4<f32>;
    var phi_5741_: vec4<f32>;
    var phi_5761_: bool;
    var phi_5777_: vec4<f32>;
    var phi_5794_: bool;
    var phi_5810_: vec4<f32>;
    var phi_5811_: vec4<f32>;
    var phi_5812_: vec4<f32>;
    var phi_19130_: bool;
    var phi_5813_: vec4<f32>;
    var phi_5814_: vec4<f32>;
    var phi_5815_: vec4<f32>;
    var phi_5816_: vec4<f32>;
    var phi_19129_: bool;
    var phi_5817_: vec4<f32>;
    var phi_5818_: vec4<f32>;
    var phi_5819_: vec4<f32>;
    var phi_5820_: vec4<f32>;
    var phi_5821_: vec4<f32>;
    var phi_5822_: vec4<f32>;
    var phi_5823_: vec4<f32>;
    var phi_5824_: vec4<f32>;
    var phi_19128_: bool;
    var phi_5825_: vec4<f32>;
    var phi_5826_: vec4<f32>;
    var phi_5827_: vec4<f32>;
    var phi_5828_: vec4<f32>;
    var phi_5829_: vec4<f32>;
    var phi_5830_: vec4<f32>;
    var phi_5831_: vec4<f32>;
    var phi_5832_: vec4<f32>;
    var phi_5833_: bool;
    var phi_6181_: f32;
    var phi_6192_: f32;
    var phi_6204_: f32;
    var phi_6215_: f32;
    var phi_6228_: f32;
    var phi_6233_: f32;
    var phi_6238_: f32;
    var phi_6243_: f32;
    var phi_6268_: f32;
    var phi_6269_: f32;
    var phi_6270_: f32;
    var phi_6271_: f32;
    var phi_6272_: f32;
    var phi_6273_: f32;
    var phi_6274_: f32;
    var phi_6275_: f32;
    var phi_6304_: f32;
    var phi_6307_: f32;
    var phi_6309_: f32;
    var phi_6311_: f32;
    var phi_6313_: u32;
    var phi_6315_: f32;
    var phi_6317_: f32;
    var phi_6319_: f32;
    var phi_6321_: f32;
    var phi_6382_: f32;
    var phi_6383_: f32;
    var phi_6384_: f32;
    var phi_6385_: f32;
    var phi_6305_: f32;
    var phi_6308_: f32;
    var phi_6310_: f32;
    var phi_6312_: f32;
    var phi_6314_: u32;
    var phi_6316_: f32;
    var phi_6318_: f32;
    var phi_6320_: f32;
    var phi_6322_: f32;
    var phi_19114_: bool;
    var phi_6465_: array<f32, 2>;
    var phi_6466_: array<f32, 2>;
    var phi_6476_: u32;
    var phi_6559_: vec4<f32>;
    var phi_6571_: vec4<f32>;
    var phi_6583_: vec4<f32>;
    var phi_6595_: vec4<f32>;
    var phi_6615_: bool;
    var phi_6631_: vec4<f32>;
    var phi_6648_: bool;
    var phi_6664_: vec4<f32>;
    var phi_6681_: bool;
    var phi_6697_: vec4<f32>;
    var phi_6714_: bool;
    var phi_6730_: vec4<f32>;
    var phi_6731_: vec4<f32>;
    var phi_6732_: vec4<f32>;
    var phi_6733_: vec4<f32>;
    var phi_6734_: vec4<f32>;
    var phi_5866_: f32;
    var phi_5877_: f32;
    var phi_5890_: f32;
    var phi_5895_: f32;
    var phi_5912_: f32;
    var phi_5913_: f32;
    var phi_5914_: f32;
    var phi_5915_: f32;
    var phi_5930_: f32;
    var phi_5933_: f32;
    var phi_5935_: f32;
    var phi_5937_: f32;
    var phi_5939_: u32;
    var phi_5941_: f32;
    var phi_5943_: f32;
    var phi_5980_: f32;
    var phi_5981_: f32;
    var phi_5931_: f32;
    var phi_5934_: f32;
    var phi_5936_: f32;
    var phi_5938_: f32;
    var phi_5940_: u32;
    var phi_5942_: f32;
    var phi_5944_: f32;
    var phi_19151_: bool;
    var phi_6030_: array<f32, 2>;
    var phi_6040_: u32;
    var phi_6087_: vec4<f32>;
    var phi_6099_: vec4<f32>;
    var phi_6119_: bool;
    var phi_6135_: vec4<f32>;
    var phi_6152_: bool;
    var phi_6168_: vec4<f32>;
    var phi_6169_: vec4<f32>;
    var phi_6170_: vec4<f32>;
    var phi_19164_: bool;
    var phi_6735_: vec4<f32>;
    var phi_6736_: vec4<f32>;
    var phi_6737_: vec4<f32>;
    var phi_6738_: vec4<f32>;
    var phi_6739_: vec4<f32>;
    var phi_6740_: vec4<f32>;
    var phi_6741_: vec4<f32>;
    var phi_6742_: vec4<f32>;
    var phi_19163_: bool;
    var phi_6743_: vec4<f32>;
    var phi_6744_: vec4<f32>;
    var phi_6745_: vec4<f32>;
    var phi_6746_: vec4<f32>;
    var phi_6747_: vec4<f32>;
    var phi_6748_: vec4<f32>;
    var phi_6749_: vec4<f32>;
    var phi_6750_: vec4<f32>;
    var phi_19162_: bool;
    var phi_2422_: vec4<f32>;
    var phi_2425_: vec4<f32>;
    var phi_2427_: vec4<f32>;
    var phi_2429_: vec4<f32>;
    var phi_2431_: vec4<f32>;
    var phi_2433_: vec4<f32>;
    var phi_2435_: vec4<f32>;
    var phi_2437_: vec4<f32>;
    var phi_2439_: u32;
    var phi_19161_: bool;
    var phi_6856_: vec4<f32>;
    var phi_6872_: vec4<f32>;
    var phi_6873_: vec4<f32>;
    var local: vec4<f32>;
    var local_1_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_6928_: bool;
    var phi_6944_: bool;
    var phi_6960_: bool;
    var phi_6976_: bool;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var phi_7039_: bool;
    var phi_7055_: bool;
    var phi_7071_: bool;
    var phi_7087_: bool;
    var phi_7094_: vec4<f32>;
    var phi_7105_: bool;
    var phi_7121_: bool;
    var phi_7137_: bool;
    var phi_7153_: bool;
    var phi_7240_: bool;
    var phi_7257_: bool;
    var phi_7274_: bool;
    var phi_7291_: bool;
    var phi_7307_: bool;
    var phi_7323_: bool;
    var phi_7339_: bool;
    var phi_7355_: bool;
    var phi_7415_: bool;
    var phi_7431_: bool;
    var phi_7447_: bool;
    var phi_7463_: bool;
    var phi_7479_: bool;
    var phi_7495_: bool;
    var phi_7511_: bool;
    var phi_7527_: bool;
    var phi_7587_: bool;
    var phi_7603_: bool;
    var phi_7619_: bool;
    var phi_7635_: bool;
    var phi_7646_: bool;
    var phi_7763_: bool;
    var phi_7769_: f32;
    var phi_7770_: f32;
    var phi_7711_: f32;
    var phi_7712_: f32;
    var phi_7771_: f32;
    var phi_7814_: f32;
    var phi_8001_: type_22_;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var phi_8126_: vec4<f32>;
    var phi_8127_: vec4<f32>;
    var phi_8128_: vec4<f32>;
    var phi_8146_: vec4<f32>;
    var phi_8161_: vec4<f32>;
    var phi_8179_: vec4<f32>;
    var phi_8207_: vec4<f32>;
    var phi_8223_: vec4<f32>;
    var phi_8224_: vec4<f32>;
    var phi_8225_: vec4<f32>;
    var phi_8226_: vec4<f32>;
    var phi_8227_: vec4<f32>;
    var phi_8228_: vec4<f32>;
    var phi_6772_: vec4<f32>;
    var phi_6785_: vec4<f32>;
    var phi_6798_: vec4<f32>;
    var phi_6814_: vec4<f32>;
    var phi_6827_: vec4<f32>;
    var phi_6840_: vec4<f32>;
    var phi_6841_: vec4<f32>;
    var phi_6842_: vec4<f32>;
    var phi_6843_: vec4<f32>;
    var phi_8229_: vec4<f32>;
    var phi_8230_: vec4<f32>;
    var phi_8231_: vec4<f32>;
    var phi_8232_: vec4<f32>;
    var phi_8233_: vec4<f32>;
    var phi_8234_: vec4<f32>;
    var phi_8235_: vec4<f32>;
    var phi_8236_: vec4<f32>;
    var phi_8237_: vec4<f32>;
    var phi_8238_: f32;
    var phi_8239_: array<vec4<f32>, 4>;
    var phi_8240_: vec4<f32>;
    var phi_8241_: vec4<f32>;
    var phi_8242_: vec4<f32>;
    var phi_8243_: vec4<f32>;
    var phi_8244_: vec4<f32>;
    var phi_8245_: vec4<f32>;
    var phi_8246_: vec4<f32>;
    var phi_8247_: vec4<f32>;
    var phi_8248_: vec4<f32>;
    var phi_8249_: vec4<f32>;
    var phi_8250_: vec4<f32>;
    var phi_8251_: f32;
    var phi_8252_: array<vec4<f32>, 4>;
    var phi_8253_: vec4<f32>;
    var phi_8254_: vec4<f32>;
    var phi_19264_: bool;
    var phi_8256_: vec4<f32>;
    var phi_8259_: vec4<f32>;
    var phi_8261_: vec4<f32>;
    var phi_8263_: vec4<f32>;
    var phi_8265_: vec4<f32>;
    var phi_8267_: vec4<f32>;
    var phi_8269_: vec4<f32>;
    var phi_8271_: vec4<f32>;
    var phi_8273_: vec4<f32>;
    var phi_8275_: vec4<f32>;
    var phi_8277_: vec4<f32>;
    var phi_8279_: u32;
    var phi_8297_: f32;
    var phi_8414_: bool;
    var phi_8420_: f32;
    var phi_8421_: f32;
    var phi_8362_: f32;
    var phi_8363_: f32;
    var phi_8422_: f32;
    var phi_8433_: f32;
    var phi_8550_: bool;
    var phi_8556_: f32;
    var phi_8557_: f32;
    var phi_8498_: f32;
    var phi_8499_: f32;
    var phi_8558_: f32;
    var phi_8569_: f32;
    var phi_8687_: bool;
    var phi_8693_: f32;
    var phi_8694_: f32;
    var phi_8635_: f32;
    var phi_8636_: f32;
    var phi_8695_: f32;
    var phi_8706_: f32;
    var phi_8824_: bool;
    var phi_8830_: f32;
    var phi_8831_: f32;
    var phi_8772_: f32;
    var phi_8773_: f32;
    var phi_8832_: f32;
    var phi_8843_: f32;
    var phi_8960_: bool;
    var phi_8966_: f32;
    var phi_8967_: f32;
    var phi_8908_: f32;
    var phi_8909_: f32;
    var phi_8968_: f32;
    var phi_8982_: f32;
    var phi_8983_: f32;
    var phi_8997_: f32;
    var phi_8998_: f32;
    var phi_9116_: bool;
    var phi_9122_: f32;
    var phi_9123_: f32;
    var phi_9064_: f32;
    var phi_9065_: f32;
    var phi_9124_: f32;
    var phi_9242_: bool;
    var phi_9248_: f32;
    var phi_9249_: f32;
    var phi_9190_: f32;
    var phi_9191_: f32;
    var phi_9250_: f32;
    var phi_9259_: bool;
    var phi_9296_: bool;
    var phi_9413_: bool;
    var phi_9419_: f32;
    var phi_9420_: f32;
    var phi_9361_: f32;
    var phi_9362_: f32;
    var phi_9421_: f32;
    var phi_9434_: bool;
    var phi_9551_: bool;
    var phi_9557_: f32;
    var phi_9558_: f32;
    var phi_9499_: f32;
    var phi_9500_: f32;
    var phi_9559_: f32;
    var phi_9589_: f32;
    var phi_9600_: f32;
    var phi_9611_: f32;
    var phi_9630_: type_19_;
    var phi_9657_: vec4<f32>;
    var phi_9661_: array<f32, 2>;
    var phi_9806_: type_19_;
    var phi_9807_: type_19_;
    var phi_9913_: type_19_;
    var phi_9915_: u32;
    var phi_9918_: type_19_;
    var phi_10019_: type_19_;
    var phi_10021_: type_19_;
    var phi_10022_: bool;
    var phi_10026_: type_19_;
    var phi_10079_: type_19_;
    var phi_9916_: u32;
    var phi_9919_: type_19_;
    var phi_19197_: bool;
    var phi_10137_: type_19_;
    var phi_10188_: type_19_;
    var phi_10299_: f32;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var phi_10310_: f32;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var phi_10321_: f32;
    var phi_10332_: f32;
    var phi_10343_: f32;
    var phi_10354_: f32;
    var phi_10412_: f32;
    var phi_10417_: f32;
    var phi_10426_: type_23_;
    var phi_10446_: vec4<f32>;
    var phi_10458_: vec4<f32>;
    var phi_10470_: vec4<f32>;
    var phi_10490_: vec4<f32>;
    var phi_10510_: vec4<f32>;
    var phi_10530_: vec4<f32>;
    var phi_10550_: vec4<f32>;
    var phi_10570_: vec4<f32>;
    var phi_10571_: vec4<f32>;
    var phi_10572_: vec4<f32>;
    var phi_10573_: vec4<f32>;
    var phi_10574_: vec4<f32>;
    var phi_10575_: vec4<f32>;
    var phi_10576_: vec4<f32>;
    var phi_10577_: vec4<f32>;
    var phi_10578_: vec4<f32>;
    var phi_10579_: vec4<f32>;
    var phi_10580_: vec4<f32>;
    var phi_10581_: vec4<f32>;
    var phi_10582_: vec4<f32>;
    var phi_10583_: vec4<f32>;
    var phi_10584_: vec4<f32>;
    var phi_10585_: vec4<f32>;
    var phi_10586_: vec4<f32>;
    var phi_10603_: f32;
    var phi_10604_: f32;
    var phi_10618_: f32;
    var phi_10619_: f32;
    var phi_10737_: bool;
    var phi_10743_: f32;
    var phi_10744_: f32;
    var phi_10685_: f32;
    var phi_10686_: f32;
    var phi_10745_: f32;
    var phi_10863_: bool;
    var phi_10869_: f32;
    var phi_10870_: f32;
    var phi_10811_: f32;
    var phi_10812_: f32;
    var phi_10871_: f32;
    var phi_10880_: bool;
    var phi_10917_: bool;
    var phi_11034_: bool;
    var phi_11040_: f32;
    var phi_11041_: f32;
    var phi_10982_: f32;
    var phi_10983_: f32;
    var phi_11042_: f32;
    var phi_11055_: bool;
    var phi_11172_: bool;
    var phi_11178_: f32;
    var phi_11179_: f32;
    var phi_11120_: f32;
    var phi_11121_: f32;
    var phi_11180_: f32;
    var phi_11210_: f32;
    var phi_11221_: f32;
    var phi_11232_: f32;
    var phi_11251_: type_19_;
    var phi_11278_: vec4<f32>;
    var phi_11282_: array<f32, 2>;
    var phi_11427_: type_19_;
    var phi_11428_: type_19_;
    var phi_11534_: type_19_;
    var phi_11536_: u32;
    var phi_11539_: type_19_;
    var phi_11640_: type_19_;
    var phi_11642_: type_19_;
    var phi_11643_: bool;
    var phi_11647_: type_19_;
    var phi_11700_: type_19_;
    var phi_11537_: u32;
    var phi_11540_: type_19_;
    var phi_19487_: bool;
    var phi_11758_: type_19_;
    var phi_11809_: type_19_;
    var phi_11920_: f32;
    var local_32_: vec4<f32>;
    var local_33_: vec4<f32>;
    var local_34_: vec4<f32>;
    var local_35_: vec4<f32>;
    var phi_11931_: f32;
    var local_36_: vec4<f32>;
    var local_37_: vec4<f32>;
    var local_38_: vec4<f32>;
    var local_39_: vec4<f32>;
    var phi_11942_: f32;
    var phi_11953_: f32;
    var phi_11964_: f32;
    var phi_11975_: f32;
    var phi_12033_: f32;
    var phi_12038_: f32;
    var phi_12047_: type_23_;
    var phi_12067_: vec4<f32>;
    var phi_12079_: vec4<f32>;
    var phi_12091_: vec4<f32>;
    var phi_12111_: vec4<f32>;
    var phi_12131_: vec4<f32>;
    var phi_12151_: vec4<f32>;
    var phi_12171_: vec4<f32>;
    var phi_12191_: vec4<f32>;
    var phi_12192_: vec4<f32>;
    var phi_12193_: vec4<f32>;
    var phi_12194_: vec4<f32>;
    var phi_12195_: vec4<f32>;
    var phi_12196_: vec4<f32>;
    var phi_12197_: vec4<f32>;
    var phi_12198_: vec4<f32>;
    var phi_12199_: vec4<f32>;
    var phi_12200_: vec4<f32>;
    var phi_12201_: vec4<f32>;
    var phi_12202_: vec4<f32>;
    var phi_12203_: vec4<f32>;
    var phi_12204_: vec4<f32>;
    var phi_12205_: vec4<f32>;
    var phi_12206_: vec4<f32>;
    var phi_12207_: vec4<f32>;
    var phi_19610_: bool;
    var phi_12208_: vec4<f32>;
    var phi_12209_: vec4<f32>;
    var phi_12210_: vec4<f32>;
    var phi_12211_: vec4<f32>;
    var phi_12212_: vec4<f32>;
    var phi_12213_: vec4<f32>;
    var phi_12214_: vec4<f32>;
    var phi_12215_: vec4<f32>;
    var phi_19609_: bool;
    var phi_8257_: vec4<f32>;
    var phi_8260_: vec4<f32>;
    var phi_8262_: vec4<f32>;
    var phi_8264_: vec4<f32>;
    var phi_8266_: vec4<f32>;
    var phi_8268_: vec4<f32>;
    var phi_8270_: vec4<f32>;
    var phi_8272_: vec4<f32>;
    var phi_8274_: vec4<f32>;
    var phi_8276_: vec4<f32>;
    var phi_8278_: vec4<f32>;
    var phi_8280_: u32;
    var phi_19608_: bool;
    var local_40_: vec4<f32>;
    var phi_12770_: bool;
    var local_41_: vec4<f32>;
    var phi_12787_: bool;
    var local_42_: vec4<f32>;
    var phi_12804_: bool;
    var local_43_: vec4<f32>;
    var phi_12821_: bool;
    var local_44_: vec4<f32>;
    var phi_12853_: bool;
    var local_45_: vec4<f32>;
    var phi_12870_: bool;
    var local_46_: vec4<f32>;
    var phi_12887_: bool;
    var local_47_: vec4<f32>;
    var phi_12904_: bool;
    var phi_12392_: bool;
    var phi_12409_: bool;
    var phi_12426_: bool;
    var phi_12443_: bool;
    var phi_12460_: bool;
    var phi_12477_: bool;
    var local_48_: vec4<f32>;
    var local_49_: vec4<f32>;
    var local_50_: vec4<f32>;
    var local_51_: vec4<f32>;
    var local_52_: vec4<f32>;
    var local_53_: vec4<f32>;
    var local_54_: vec4<f32>;
    var local_55_: vec4<f32>;
    var phi_12597_: bool;
    var phi_12615_: bool;
    var phi_12633_: bool;
    var phi_12651_: bool;
    var phi_12670_: bool;
    var phi_12688_: bool;
    var phi_12243_: bool;
    var phi_12260_: bool;
    var phi_12277_: bool;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;
    var local_58_: vec4<f32>;
    var local_59_: vec4<f32>;
    var phi_12308_: bool;
    var phi_12339_: bool;
    var phi_12370_: bool;
    var local_60_: vec4<f32>;
    var local_61_: vec4<f32>;
    var local_62_: vec4<f32>;
    var phi_12726_: type_24_;
    var phi_12921_: vec4<f32>;
    var phi_12922_: vec4<f32>;
    var phi_12923_: vec4<f32>;
    var phi_12924_: vec4<f32>;
    var phi_12925_: vec4<f32>;
    var phi_12926_: vec4<f32>;
    var local_63_: vec4<f32>;
    var phi_13106_: bool;
    var local_64_: vec4<f32>;
    var phi_13123_: bool;
    var local_65_: vec4<f32>;
    var phi_13140_: bool;
    var local_66_: vec4<f32>;
    var phi_13157_: bool;
    var local_67_: vec4<f32>;
    var phi_13186_: bool;
    var local_68_: vec4<f32>;
    var phi_13203_: bool;
    var local_69_: vec4<f32>;
    var phi_13220_: bool;
    var local_70_: vec4<f32>;
    var phi_13237_: bool;
    var local_71_: vec4<f32>;
    var phi_13266_: bool;
    var local_72_: vec4<f32>;
    var phi_13283_: bool;
    var local_73_: vec4<f32>;
    var phi_13300_: bool;
    var local_74_: vec4<f32>;
    var phi_13317_: bool;
    var local_75_: vec4<f32>;
    var phi_13346_: bool;
    var local_76_: vec4<f32>;
    var phi_13363_: bool;
    var local_77_: vec4<f32>;
    var phi_13380_: bool;
    var local_78_: vec4<f32>;
    var phi_13397_: bool;
    var local_79_: vec4<f32>;
    var phi_12947_: bool;
    var local_80_: vec4<f32>;
    var phi_12964_: bool;
    var local_81_: vec4<f32>;
    var phi_12981_: bool;
    var local_82_: vec4<f32>;
    var phi_12998_: bool;
    var local_83_: vec4<f32>;
    var phi_13027_: bool;
    var local_84_: vec4<f32>;
    var phi_13044_: bool;
    var local_85_: vec4<f32>;
    var phi_13061_: bool;
    var local_86_: vec4<f32>;
    var phi_13078_: bool;
    var phi_13414_: vec4<f32>;
    var phi_13415_: vec4<f32>;
    var phi_13416_: vec4<f32>;
    var phi_13417_: vec4<f32>;
    var phi_13418_: vec4<f32>;
    var phi_13419_: vec4<f32>;
    var local_87_: vec4<f32>;
    var local_88_: vec4<f32>;
    var local_89_: vec4<f32>;
    var local_90_: vec4<f32>;
    var phi_13439_: bool;
    var phi_13455_: bool;
    var phi_13471_: bool;
    var phi_13487_: bool;
    var phi_13521_: u32;
    var phi_13522_: u32;
    var phi_19637_: bool;
    var phi_13622_: bool;
    var phi_13640_: bool;
    var phi_13658_: bool;
    var phi_13676_: bool;
    var local_91_: vec4<f32>;
    var local_92_: vec4<f32>;
    var local_93_: vec4<f32>;
    var local_94_: vec4<f32>;
    var phi_13713_: bool;
    var phi_13729_: bool;
    var phi_13745_: bool;
    var phi_13761_: bool;
    var phi_13795_: u32;
    var phi_13796_: u32;
    var phi_19766_: bool;
    var phi_13896_: bool;
    var phi_13914_: bool;
    var phi_13932_: bool;
    var phi_13950_: bool;
    var local_95_: vec4<f32>;
    var local_96_: vec4<f32>;
    var local_97_: vec4<f32>;
    var local_98_: vec4<f32>;
    var phi_13990_: bool;
    var phi_14006_: bool;
    var phi_14022_: bool;
    var phi_14038_: bool;
    var phi_14072_: u32;
    var phi_14073_: u32;
    var phi_19788_: bool;
    var phi_14173_: bool;
    var phi_14191_: bool;
    var phi_14209_: bool;
    var phi_14227_: bool;
    var local_99_: vec4<f32>;
    var local_100_: vec4<f32>;
    var local_101_: vec4<f32>;
    var local_102_: vec4<f32>;
    var phi_14264_: bool;
    var phi_14280_: bool;
    var phi_14296_: bool;
    var phi_14312_: bool;
    var phi_14346_: u32;
    var phi_14347_: u32;
    var phi_19810_: bool;
    var phi_14447_: bool;
    var phi_14465_: bool;
    var phi_14483_: bool;
    var phi_14501_: bool;
    var local_103_: vec4<f32>;
    var local_104_: vec4<f32>;
    var local_105_: vec4<f32>;
    var local_106_: vec4<f32>;
    var phi_14538_: bool;
    var phi_14554_: bool;
    var phi_14570_: bool;
    var phi_14586_: bool;
    var phi_14620_: u32;
    var phi_14621_: u32;
    var phi_19832_: bool;
    var phi_14721_: bool;
    var phi_14739_: bool;
    var phi_14757_: bool;
    var phi_14775_: bool;
    var phi_19866_: bool;
    var phi_14816_: bool;
    var phi_14832_: bool;
    var phi_14848_: bool;
    var phi_14864_: bool;
    var phi_14898_: u32;
    var phi_14899_: u32;
    var phi_19854_: bool;
    var phi_14999_: bool;
    var phi_15017_: bool;
    var phi_15035_: bool;
    var phi_15053_: bool;
    var phi_15090_: bool;
    var phi_15106_: bool;
    var phi_15122_: bool;
    var phi_15138_: bool;
    var phi_15172_: u32;
    var phi_15173_: u32;
    var phi_19877_: bool;
    var phi_15273_: bool;
    var phi_15291_: bool;
    var phi_15309_: bool;
    var phi_15327_: bool;
    var phi_15364_: bool;
    var phi_15380_: bool;
    var phi_15396_: bool;
    var phi_15412_: bool;
    var phi_15446_: u32;
    var phi_15447_: u32;
    var phi_19899_: bool;
    var phi_15547_: bool;
    var phi_15565_: bool;
    var phi_15583_: bool;
    var phi_15601_: bool;
    var phi_15639_: bool;
    var phi_15655_: bool;
    var phi_15671_: bool;
    var phi_15687_: bool;
    var phi_15721_: u32;
    var phi_15722_: u32;
    var phi_19921_: bool;
    var phi_15822_: bool;
    var phi_15840_: bool;
    var phi_15858_: bool;
    var phi_15876_: bool;
    var phi_15914_: bool;
    var phi_15930_: bool;
    var phi_15946_: bool;
    var phi_15962_: bool;
    var phi_15996_: u32;
    var phi_15997_: u32;
    var phi_19943_: bool;
    var phi_16097_: bool;
    var phi_16115_: bool;
    var phi_16133_: bool;
    var phi_16151_: bool;
    var phi_16189_: bool;
    var phi_16205_: bool;
    var phi_16221_: bool;
    var phi_16237_: bool;
    var phi_16271_: u32;
    var phi_16272_: u32;
    var phi_19965_: bool;
    var phi_16372_: bool;
    var phi_16390_: bool;
    var phi_16408_: bool;
    var phi_16426_: bool;
    var phi_16464_: bool;
    var phi_16480_: bool;
    var phi_16496_: bool;
    var phi_16512_: bool;
    var phi_16546_: u32;
    var phi_16547_: u32;
    var phi_19987_: bool;
    var phi_16647_: bool;
    var phi_16665_: bool;
    var phi_16683_: bool;
    var phi_16701_: bool;
    var phi_16734_: bool;
    var phi_16816_: u32;
    var phi_16817_: u32;
    var phi_20009_: bool;
    var phi_16917_: bool;
    var phi_16935_: bool;
    var phi_16953_: bool;
    var phi_16971_: bool;
    var phi_20043_: bool;
    var phi_17012_: bool;
    var phi_17028_: bool;
    var phi_17044_: bool;
    var phi_17060_: bool;
    var phi_17094_: u32;
    var phi_17095_: u32;
    var phi_20031_: bool;
    var phi_17195_: bool;
    var phi_17213_: bool;
    var phi_17231_: bool;
    var phi_17249_: bool;
    var phi_17286_: bool;
    var phi_17302_: bool;
    var phi_17318_: bool;
    var phi_17334_: bool;
    var phi_17368_: u32;
    var phi_17369_: u32;
    var phi_20054_: bool;
    var phi_17469_: bool;
    var phi_17487_: bool;
    var phi_17505_: bool;
    var phi_17523_: bool;
    var phi_17560_: bool;
    var phi_17576_: bool;
    var phi_17592_: bool;
    var phi_17608_: bool;
    var phi_17642_: u32;
    var phi_17643_: u32;
    var phi_20076_: bool;
    var phi_17743_: bool;
    var phi_17761_: bool;
    var phi_17779_: bool;
    var phi_17797_: bool;
    var phi_17834_: bool;
    var phi_17850_: bool;
    var phi_17866_: bool;
    var phi_17882_: bool;
    var phi_17916_: u32;
    var phi_17917_: u32;
    var phi_20098_: bool;
    var phi_18017_: bool;
    var phi_18035_: bool;
    var phi_18053_: bool;
    var phi_18071_: bool;
    var phi_18108_: bool;
    var phi_18124_: bool;
    var phi_18140_: bool;
    var phi_18156_: bool;
    var phi_18190_: u32;
    var phi_18191_: u32;
    var phi_20120_: bool;
    var phi_18291_: bool;
    var phi_18309_: bool;
    var phi_18327_: bool;
    var phi_18345_: bool;
    var phi_18382_: bool;
    var phi_18398_: bool;
    var phi_18414_: bool;
    var phi_18430_: bool;
    var phi_18464_: u32;
    var phi_18465_: u32;
    var phi_20142_: bool;
    var phi_18565_: bool;
    var phi_18583_: bool;
    var phi_18601_: bool;
    var phi_18619_: bool;
    var phi_177_: vec4<f32>;
    var phi_190_: vec4<f32>;
    var phi_203_: vec4<f32>;
    var phi_216_: vec4<f32>;
    var phi_229_: vec4<f32>;
    var phi_242_: vec4<f32>;
    var phi_255_: vec4<f32>;
    var phi_268_: vec4<f32>;
    var phi_20182_: bool;
    var phi_274_: vec4<f32>;
    var phi_277_: vec4<f32>;
    var phi_279_: vec4<f32>;
    var phi_281_: vec4<f32>;
    var phi_283_: u32;
    var phi_20181_: bool;
    var phi_292_: vec4<f32>;
    var phi_295_: vec4<f32>;
    var phi_297_: vec4<f32>;
    var phi_299_: vec4<f32>;
    var phi_301_: u32;
    var phi_333_: vec4<f32>;
    var phi_346_: vec4<f32>;
    var phi_355_: type_19_;
    var phi_393_: f32;
    var phi_404_: f32;
    var phi_370_: f32;
    var phi_381_: f32;
    var phi_406_: array<f32, 2>;
    var phi_551_: type_19_;
    var phi_552_: type_19_;
    var phi_658_: type_19_;
    var phi_660_: u32;
    var phi_663_: type_19_;
    var phi_764_: type_19_;
    var phi_766_: type_19_;
    var phi_767_: bool;
    var phi_771_: type_19_;
    var phi_824_: type_19_;
    var phi_661_: u32;
    var phi_664_: type_19_;
    var phi_20164_: bool;
    var phi_882_: type_19_;
    var phi_933_: type_19_;
    var phi_1025_: vec4<f32>;
    var phi_1039_: bool;
    var phi_1055_: bool;
    var phi_1156_: bool;
    var phi_1172_: vec4<f32>;
    var phi_1183_: bool;
    var phi_1199_: vec4<f32>;
    var phi_1102_: bool;
    var phi_1118_: vec4<f32>;
    var phi_1129_: bool;
    var phi_1145_: vec4<f32>;
    var phi_1200_: vec4<f32>;
    var phi_1201_: vec4<f32>;
    var phi_1202_: vec4<f32>;
    var phi_1203_: vec4<f32>;
    var phi_1204_: vec4<f32>;
    var phi_1205_: vec4<f32>;
    var phi_1206_: vec4<f32>;
    var phi_1207_: vec4<f32>;
    var phi_20195_: bool;
    var phi_293_: vec4<f32>;
    var phi_296_: vec4<f32>;
    var phi_298_: vec4<f32>;
    var phi_300_: vec4<f32>;
    var phi_302_: u32;
    var phi_20194_: bool;
    var phi_20220_: bool;
    var phi_275_: vec4<f32>;
    var phi_278_: vec4<f32>;
    var phi_280_: vec4<f32>;
    var phi_282_: vec4<f32>;
    var phi_284_: u32;
    var phi_20219_: bool;
    var local_107_: vec4<f32>;
    var local_108_: vec4<f32>;
    var local_109_: vec4<f32>;
    var local_110_: vec4<f32>;
    var local_111_: vec4<f32>;
    var local_112_: vec4<f32>;
    var local_113_: vec4<f32>;
    var local_114_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e86_ = wg_id_1_;
            let _e87_ = local_id_1_;
            let _e89_ = arrayLength((&inputs.member));
            let _e91_ = arrayLength((&mod_inputs.member));
            let _e93_ = arrayLength((&stage_params.member));
            let _e95_ = arrayLength((&tile_checkpoints.member));
            let _e97_ = arrayLength((&upstream_adjs.member));
            let _e99_ = arrayLength((&downstream_adjs.member));
            let _e101_ = arrayLength((&param_grads.member));
            let _e103_ = arrayLength((&tile_adj_boundaries.member));
            let _e105_ = (_e87_.x & 255u);
            let _e110_ = uniforms.member.member_2_;
            let _e113_ = uniforms.member.member_3_;
            let _e116_ = uniforms.member.member;
            let _e119_ = uniforms.member.member_1_;
            if (_e86_.y >= _e110_) {
            } else {
                if (_e86_.z >= _e113_) {
                } else {
                    if (_e119_ == 0u) {
                    } else {
                        if (_e116_ == 0u) {
                        } else {
                            let _e125_ = ((_e86_.z * _e110_) + _e86_.y);
                            let _e126_ = (_e113_ * _e110_);
                            let _e129_ = uniforms.member.member_7_;
                            let _e131_ = ((_e129_ & 1u) != 0u);
                            let _e134_ = uniforms.member.member_5_;
                            if (_e134_ == 1u) {
                                let _e9261_ = (_e125_ * 8u);
                                let _e9262_ = (_e9261_ < _e103_);
                                if _e9262_ {
                                    if _e9262_ {
                                    } else {
                                        break;
                                    }
                                    let _e9265_ = tile_adj_boundaries.member[_e9261_];
                                    phi_177_ = _e9265_;
                                } else {
                                    phi_177_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9267_ = phi_177_;
                                let _e9268_ = (_e9261_ + 1u);
                                let _e9269_ = (_e9268_ < _e103_);
                                if _e9269_ {
                                    if _e9269_ {
                                    } else {
                                        break;
                                    }
                                    let _e9272_ = tile_adj_boundaries.member[_e9268_];
                                    phi_190_ = _e9272_;
                                } else {
                                    phi_190_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9274_ = phi_190_;
                                let _e9275_ = (_e9261_ + 2u);
                                let _e9276_ = (_e9275_ < _e103_);
                                if _e9276_ {
                                    if _e9276_ {
                                    } else {
                                        break;
                                    }
                                    let _e9279_ = tile_adj_boundaries.member[_e9275_];
                                    phi_203_ = _e9279_;
                                } else {
                                    phi_203_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9281_ = phi_203_;
                                let _e9282_ = (_e9261_ + 3u);
                                let _e9283_ = (_e9282_ < _e103_);
                                if _e9283_ {
                                    if _e9283_ {
                                    } else {
                                        break;
                                    }
                                    let _e9286_ = tile_adj_boundaries.member[_e9282_];
                                    phi_216_ = _e9286_;
                                } else {
                                    phi_216_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9288_ = phi_216_;
                                let _e9289_ = (_e9261_ + 4u);
                                let _e9290_ = (_e9289_ < _e103_);
                                if _e9290_ {
                                    if _e9290_ {
                                    } else {
                                        break;
                                    }
                                    let _e9293_ = tile_adj_boundaries.member[_e9289_];
                                    phi_229_ = _e9293_;
                                } else {
                                    phi_229_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9295_ = phi_229_;
                                let _e9296_ = (_e9261_ + 5u);
                                let _e9297_ = (_e9296_ < _e103_);
                                if _e9297_ {
                                    if _e9297_ {
                                    } else {
                                        break;
                                    }
                                    let _e9300_ = tile_adj_boundaries.member[_e9296_];
                                    phi_242_ = _e9300_;
                                } else {
                                    phi_242_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9302_ = phi_242_;
                                let _e9303_ = (_e9261_ + 6u);
                                let _e9304_ = (_e9303_ < _e103_);
                                if _e9304_ {
                                    if _e9304_ {
                                    } else {
                                        break;
                                    }
                                    let _e9307_ = tile_adj_boundaries.member[_e9303_];
                                    phi_255_ = _e9307_;
                                } else {
                                    phi_255_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9309_ = phi_255_;
                                let _e9310_ = (_e9261_ + 7u);
                                let _e9311_ = (_e9310_ < _e103_);
                                if _e9311_ {
                                    if _e9311_ {
                                    } else {
                                        break;
                                    }
                                    let _e9314_ = tile_adj_boundaries.member[_e9310_];
                                    phi_268_ = _e9314_;
                                } else {
                                    phi_268_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9316_ = phi_268_;
                                phi_20182_ = false;
                                phi_274_ = _e9316_;
                                phi_277_ = _e9309_;
                                phi_279_ = _e9302_;
                                phi_281_ = _e9295_;
                                phi_283_ = 0u;
                                loop {
                                    let _e9319_ = phi_20182_;
                                    let _e9321_ = phi_274_;
                                    let _e9323_ = phi_277_;
                                    let _e9325_ = phi_279_;
                                    let _e9327_ = phi_281_;
                                    let _e9329_ = phi_283_;
                                    local_107_ = _e9327_;
                                    local_108_ = _e9325_;
                                    local_109_ = _e9323_;
                                    local_110_ = _e9321_;
                                    let _e9330_ = (_e9329_ < select(2u, 1u, _e131_));
                                    if _e9330_ {
                                        phi_20181_ = _e9319_;
                                        phi_292_ = _e9321_;
                                        phi_295_ = _e9323_;
                                        phi_297_ = _e9325_;
                                        phi_299_ = _e9327_;
                                        phi_301_ = 0u;
                                        loop {
                                            let _e9332_ = phi_20181_;
                                            let _e9334_ = phi_292_;
                                            let _e9336_ = phi_295_;
                                            let _e9338_ = phi_297_;
                                            let _e9340_ = phi_299_;
                                            let _e9342_ = phi_301_;
                                            local_111_ = _e9334_;
                                            local_112_ = _e9336_;
                                            local_113_ = _e9338_;
                                            local_114_ = _e9340_;
                                            let _e9343_ = (_e9342_ < 4u);
                                            if _e9343_ {
                                                let _e9344_ = (_e105_ < _e119_);
                                                if _e9344_ {
                                                    let _e9353_ = (((_e126_ * 8u) + (((_e125_ * _e119_) + _e105_) * 16u)) + (((_e9329_ * 4u) + _e9342_) * 2u));
                                                    let _e9354_ = (_e9353_ < _e103_);
                                                    if _e9354_ {
                                                        if _e9354_ {
                                                        } else {
                                                            phi_20194_ = true;
                                                            break;
                                                        }
                                                        let _e9357_ = tile_adj_boundaries.member[_e9353_];
                                                        phi_333_ = _e9357_;
                                                    } else {
                                                        phi_333_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e9359_ = phi_333_;
                                                    let _e9360_ = (_e9353_ + 1u);
                                                    let _e9361_ = (_e9360_ < _e103_);
                                                    if _e9361_ {
                                                        if _e9361_ {
                                                        } else {
                                                            phi_20194_ = true;
                                                            break;
                                                        }
                                                        let _e9364_ = tile_adj_boundaries.member[_e9360_];
                                                        phi_346_ = _e9364_;
                                                    } else {
                                                        phi_346_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e9366_ = phi_346_;
                                                    phi_355_ = type_19_(_e9359_.x, _e9359_.y, _e9359_.z, _e9359_.w, _e9366_.x, _e9366_.y);
                                                } else {
                                                    phi_355_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9375_ = phi_355_;
                                                let _e9376_ = (_e9329_ == 0u);
                                                if _e9376_ {
                                                    let _e9393_ = (_e9342_ & 3u);
                                                    switch bitcast<i32>(_e9393_) {
                                                        case 0: {
                                                            phi_370_ = _e9267_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_370_ = _e9267_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_370_ = _e9267_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_370_ = _e9267_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9400_ = phi_370_;
                                                    switch bitcast<i32>(_e9393_) {
                                                        case 0: {
                                                            phi_381_ = _e9274_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_381_ = _e9274_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_381_ = _e9274_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_381_ = _e9274_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9407_ = phi_381_;
                                                    phi_406_ = array<f32, 2>(_e9400_, _e9407_);
                                                } else {
                                                    let _e9377_ = (_e9342_ & 3u);
                                                    switch bitcast<i32>(_e9377_) {
                                                        case 0: {
                                                            phi_393_ = _e9281_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_393_ = _e9281_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_393_ = _e9281_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_393_ = _e9281_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9384_ = phi_393_;
                                                    switch bitcast<i32>(_e9377_) {
                                                        case 0: {
                                                            phi_404_ = _e9288_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_404_ = _e9288_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_404_ = _e9288_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_404_ = _e9288_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9391_ = phi_404_;
                                                    phi_406_ = array<f32, 2>(_e9384_, _e9391_);
                                                }
                                                let _e9410_ = phi_406_;
                                                let _e9411_ = (_e105_ & 255u);
                                                let _e9413_ = (_e9411_ >> bitcast<u32>(1i));
                                                let _e9415_ = ((_e9411_ & 1u) != 0u);
                                                if _e9415_ {
                                                    let _e9416_ = (_e9413_ & 127u);
                                                    if (_e9416_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9416_] = _e9375_.member;
                                                    let _e9421_ = (128u + _e9416_);
                                                    if (_e9421_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9421_] = _e9375_.member_1_;
                                                    let _e9425_ = (256u + _e9416_);
                                                    if (_e9425_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9425_] = _e9375_.member_2_;
                                                    let _e9429_ = (384u + _e9416_);
                                                    if (_e9429_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9429_] = _e9375_.member_3_;
                                                    let _e9433_ = (512u + _e9416_);
                                                    if (_e9433_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9433_] = _e9375_.member_4_;
                                                    let _e9437_ = (640u + _e9416_);
                                                    if (_e9437_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9437_] = _e9375_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e9415_ {
                                                    phi_551_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_552_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e9440_ = (_e9413_ & 127u);
                                                    if (_e9440_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9443_ = scan_scratch[_e9440_];
                                                    let _e9444_ = (128u + _e9440_);
                                                    if (_e9444_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9447_ = scan_scratch[_e9444_];
                                                    let _e9448_ = (256u + _e9440_);
                                                    if (_e9448_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9451_ = scan_scratch[_e9448_];
                                                    let _e9452_ = (384u + _e9440_);
                                                    if (_e9452_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9455_ = scan_scratch[_e9452_];
                                                    let _e9456_ = (512u + _e9440_);
                                                    if (_e9456_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9459_ = scan_scratch[_e9456_];
                                                    let _e9460_ = (640u + _e9440_);
                                                    if (_e9460_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9463_ = scan_scratch[_e9460_];
                                                    phi_551_ = type_19_(((_e9375_.member * _e9443_) + (_e9375_.member_1_ * _e9451_)), ((_e9375_.member * _e9447_) + (_e9375_.member_1_ * _e9455_)), ((_e9375_.member_2_ * _e9443_) + (_e9375_.member_3_ * _e9451_)), ((_e9375_.member_2_ * _e9447_) + (_e9375_.member_3_ * _e9455_)), (((_e9375_.member * _e9459_) + (_e9375_.member_1_ * _e9463_)) + _e9375_.member_4_), (((_e9375_.member_2_ * _e9459_) + (_e9375_.member_3_ * _e9463_)) + _e9375_.member_5_));
                                                    phi_552_ = type_19_(_e9443_, _e9447_, _e9451_, _e9455_, _e9459_, _e9463_);
                                                }
                                                let _e9493_ = phi_551_;
                                                let _e9495_ = phi_552_;
                                                workgroupBarrier();
                                                if _e9415_ {
                                                } else {
                                                    let _e9496_ = (_e9413_ & 127u);
                                                    if (_e9496_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9496_] = _e9493_.member;
                                                    let _e9501_ = (128u + _e9496_);
                                                    if (_e9501_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9501_] = _e9493_.member_1_;
                                                    let _e9505_ = (256u + _e9496_);
                                                    if (_e9505_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9505_] = _e9493_.member_2_;
                                                    let _e9509_ = (384u + _e9496_);
                                                    if (_e9509_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9509_] = _e9493_.member_3_;
                                                    let _e9513_ = (512u + _e9496_);
                                                    if (_e9513_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9513_] = _e9493_.member_4_;
                                                    let _e9517_ = (640u + _e9496_);
                                                    if (_e9517_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9517_] = _e9493_.member_5_;
                                                }
                                                workgroupBarrier();
                                                let _e9520_ = (_e9411_ < 128u);
                                                if _e9520_ {
                                                    let _e9521_ = (_e9411_ & 127u);
                                                    if (_e9521_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9524_ = scan_scratch[_e9521_];
                                                    let _e9525_ = (128u + _e9521_);
                                                    if (_e9525_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9528_ = scan_scratch[_e9525_];
                                                    let _e9529_ = (256u + _e9521_);
                                                    if (_e9529_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9532_ = scan_scratch[_e9529_];
                                                    let _e9533_ = (384u + _e9521_);
                                                    if (_e9533_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9536_ = scan_scratch[_e9533_];
                                                    let _e9537_ = (512u + _e9521_);
                                                    if (_e9537_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9540_ = scan_scratch[_e9537_];
                                                    let _e9541_ = (640u + _e9521_);
                                                    if (_e9541_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9544_ = scan_scratch[_e9541_];
                                                    phi_658_ = type_19_(_e9524_, _e9528_, _e9532_, _e9536_, _e9540_, _e9544_);
                                                } else {
                                                    phi_658_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9547_ = phi_658_;
                                                phi_660_ = 1u;
                                                phi_663_ = _e9547_;
                                                loop {
                                                    let _e9549_ = phi_660_;
                                                    let _e9551_ = phi_663_;
                                                    let _e9552_ = (_e9549_ < 128u);
                                                    if _e9552_ {
                                                        if _e9520_ {
                                                            let _e9553_ = (_e9411_ + _e9549_);
                                                            let _e9554_ = (_e9553_ < 128u);
                                                            if _e9554_ {
                                                                let _e9555_ = (_e9553_ & 127u);
                                                                if (_e9555_ < 1024u) {
                                                                } else {
                                                                    phi_20164_ = true;
                                                                    break;
                                                                }
                                                                let _e9558_ = scan_scratch[_e9555_];
                                                                let _e9559_ = (128u + _e9555_);
                                                                if (_e9559_ < 1024u) {
                                                                } else {
                                                                    phi_20164_ = true;
                                                                    break;
                                                                }
                                                                let _e9562_ = scan_scratch[_e9559_];
                                                                let _e9563_ = (256u + _e9555_);
                                                                if (_e9563_ < 1024u) {
                                                                } else {
                                                                    phi_20164_ = true;
                                                                    break;
                                                                }
                                                                let _e9566_ = scan_scratch[_e9563_];
                                                                let _e9567_ = (384u + _e9555_);
                                                                if (_e9567_ < 1024u) {
                                                                } else {
                                                                    phi_20164_ = true;
                                                                    break;
                                                                }
                                                                let _e9570_ = scan_scratch[_e9567_];
                                                                let _e9571_ = (512u + _e9555_);
                                                                if (_e9571_ < 1024u) {
                                                                } else {
                                                                    phi_20164_ = true;
                                                                    break;
                                                                }
                                                                let _e9574_ = scan_scratch[_e9571_];
                                                                let _e9575_ = (640u + _e9555_);
                                                                if (_e9575_ < 1024u) {
                                                                } else {
                                                                    phi_20164_ = true;
                                                                    break;
                                                                }
                                                                let _e9578_ = scan_scratch[_e9575_];
                                                                phi_764_ = type_19_(((_e9551_.member * _e9558_) + (_e9551_.member_1_ * _e9566_)), ((_e9551_.member * _e9562_) + (_e9551_.member_1_ * _e9570_)), ((_e9551_.member_2_ * _e9558_) + (_e9551_.member_3_ * _e9566_)), ((_e9551_.member_2_ * _e9562_) + (_e9551_.member_3_ * _e9570_)), (((_e9551_.member * _e9574_) + (_e9551_.member_1_ * _e9578_)) + _e9551_.member_4_), (((_e9551_.member_2_ * _e9574_) + (_e9551_.member_3_ * _e9578_)) + _e9551_.member_5_));
                                                            } else {
                                                                phi_764_ = type_19_();
                                                            }
                                                            let _e9607_ = phi_764_;
                                                            phi_766_ = _e9607_;
                                                            phi_767_ = select(true, false, _e9554_);
                                                        } else {
                                                            phi_766_ = type_19_();
                                                            phi_767_ = true;
                                                        }
                                                        let _e9610_ = phi_766_;
                                                        let _e9612_ = phi_767_;
                                                        if _e9612_ {
                                                            phi_771_ = _e9551_;
                                                        } else {
                                                            phi_771_ = _e9610_;
                                                        }
                                                        let _e9614_ = phi_771_;
                                                        workgroupBarrier();
                                                        if _e9520_ {
                                                            let _e9615_ = (_e9411_ & 127u);
                                                            if (_e9615_ < 1024u) {
                                                            } else {
                                                                phi_20164_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9615_] = _e9614_.member;
                                                            let _e9620_ = (128u + _e9615_);
                                                            if (_e9620_ < 1024u) {
                                                            } else {
                                                                phi_20164_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9620_] = _e9614_.member_1_;
                                                            let _e9624_ = (256u + _e9615_);
                                                            if (_e9624_ < 1024u) {
                                                            } else {
                                                                phi_20164_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9624_] = _e9614_.member_2_;
                                                            let _e9628_ = (384u + _e9615_);
                                                            if (_e9628_ < 1024u) {
                                                            } else {
                                                                phi_20164_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9628_] = _e9614_.member_3_;
                                                            let _e9632_ = (512u + _e9615_);
                                                            if (_e9632_ < 1024u) {
                                                            } else {
                                                                phi_20164_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9632_] = _e9614_.member_4_;
                                                            let _e9636_ = (640u + _e9615_);
                                                            if (_e9636_ < 1024u) {
                                                            } else {
                                                                phi_20164_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9636_] = _e9614_.member_5_;
                                                            phi_824_ = _e9614_;
                                                        } else {
                                                            phi_824_ = _e9551_;
                                                        }
                                                        let _e9640_ = phi_824_;
                                                        workgroupBarrier();
                                                        phi_661_ = (_e9549_ << bitcast<u32>(1i));
                                                        phi_664_ = _e9640_;
                                                    } else {
                                                        phi_661_ = u32();
                                                        phi_664_ = type_19_();
                                                    }
                                                    let _e9644_ = phi_661_;
                                                    let _e9646_ = phi_664_;
                                                    phi_660_ = _e9644_;
                                                    phi_663_ = _e9646_;
                                                    phi_20164_ = _e9332_;
                                                    if !(_e9552_) {
                                                        break;
                                                    }
                                                }
                                                let _e9649_ = phi_20164_;
                                                phi_20194_ = _e9649_;
                                                if _e9649_ {
                                                    break;
                                                }
                                                let _e9650_ = (_e9413_ + 1u);
                                                if (_e9650_ < 128u) {
                                                    let _e9652_ = (_e9650_ & 127u);
                                                    if (_e9652_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9655_ = scan_scratch[_e9652_];
                                                    let _e9656_ = (128u + _e9652_);
                                                    if (_e9656_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9659_ = scan_scratch[_e9656_];
                                                    let _e9660_ = (256u + _e9652_);
                                                    if (_e9660_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9663_ = scan_scratch[_e9660_];
                                                    let _e9664_ = (384u + _e9652_);
                                                    if (_e9664_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9667_ = scan_scratch[_e9664_];
                                                    let _e9668_ = (512u + _e9652_);
                                                    if (_e9668_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9671_ = scan_scratch[_e9668_];
                                                    let _e9672_ = (640u + _e9652_);
                                                    if (_e9672_ < 1024u) {
                                                    } else {
                                                        phi_20194_ = true;
                                                        break;
                                                    }
                                                    let _e9675_ = scan_scratch[_e9672_];
                                                    phi_882_ = type_19_(_e9655_, _e9659_, _e9663_, _e9667_, _e9671_, _e9675_);
                                                } else {
                                                    phi_882_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9678_ = phi_882_;
                                                if _e9415_ {
                                                    phi_933_ = _e9678_;
                                                } else {
                                                    phi_933_ = type_19_(((_e9495_.member * _e9678_.member) + (_e9495_.member_1_ * _e9678_.member_2_)), ((_e9495_.member * _e9678_.member_1_) + (_e9495_.member_1_ * _e9678_.member_3_)), ((_e9495_.member_2_ * _e9678_.member) + (_e9495_.member_3_ * _e9678_.member_2_)), ((_e9495_.member_2_ * _e9678_.member_1_) + (_e9495_.member_3_ * _e9678_.member_3_)), (((_e9495_.member * _e9678_.member_4_) + (_e9495_.member_1_ * _e9678_.member_5_)) + _e9495_.member_4_), (((_e9495_.member_2_ * _e9678_.member_4_) + (_e9495_.member_3_ * _e9678_.member_5_)) + _e9495_.member_5_));
                                                }
                                                let _e9713_ = phi_933_;
                                                let _e9715_ = scan_scratch[0];
                                                let _e9717_ = scan_scratch[128];
                                                let _e9719_ = scan_scratch[256];
                                                let _e9721_ = scan_scratch[384];
                                                let _e9723_ = scan_scratch[512];
                                                let _e9725_ = scan_scratch[640];
                                                workgroupBarrier();
                                                if _e9344_ {
                                                    let _e9751_ = ((((_e126_ * 8u) + (((_e125_ * _e119_) + _e105_) * 16u)) + (((_e9329_ * 4u) + _e9342_) * 2u)) + 1u);
                                                    let _e9752_ = (_e9751_ < _e103_);
                                                    if _e9752_ {
                                                        if _e9752_ {
                                                        } else {
                                                            phi_20194_ = true;
                                                            break;
                                                        }
                                                        let _e9755_ = tile_adj_boundaries.member[_e9751_];
                                                        phi_1025_ = _e9755_;
                                                    } else {
                                                        phi_1025_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e9757_ = phi_1025_;
                                                    let _e9760_ = bitcast<u32>((((_e9713_.member * _e9410_[0]) + (_e9713_.member_1_ * _e9410_[1])) + _e9713_.member_4_));
                                                    let _e9761_ = (_e9760_ & 2139095040u);
                                                    if (_e9761_ == 2139095040u) {
                                                        phi_1039_ = true;
                                                    } else {
                                                        phi_1039_ = (_e9761_ == 0u);
                                                    }
                                                    let _e9765_ = phi_1039_;
                                                    let _e9768_ = bitcast<u32>((((_e9713_.member_2_ * _e9410_[0]) + (_e9713_.member_3_ * _e9410_[1])) + _e9713_.member_5_));
                                                    let _e9769_ = (_e9768_ & 2139095040u);
                                                    if (_e9769_ == 2139095040u) {
                                                        phi_1055_ = true;
                                                    } else {
                                                        phi_1055_ = (_e9769_ == 0u);
                                                    }
                                                    let _e9773_ = phi_1055_;
                                                    if _e9752_ {
                                                        if _e9752_ {
                                                        } else {
                                                            phi_20194_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e9751_] = vec4<f32>(_e9757_.x, _e9757_.y, bitcast<f32>(select(_e9760_, 0u, _e9765_)), bitcast<f32>(select(_e9768_, 0u, _e9773_)));
                                                    }
                                                }
                                                if (_e105_ == 0u) {
                                                    let _e9783_ = (((_e9715_ * _e9410_[0]) + (_e9717_ * _e9410_[1])) + _e9723_);
                                                    let _e9787_ = (((_e9719_ * _e9410_[0]) + (_e9721_ * _e9410_[1])) + _e9725_);
                                                    if _e9376_ {
                                                        let _e9851_ = bitcast<u32>(_e9783_);
                                                        let _e9852_ = (_e9851_ & 2139095040u);
                                                        if (_e9852_ == 2139095040u) {
                                                            phi_1102_ = true;
                                                        } else {
                                                            phi_1102_ = (_e9852_ == 0u);
                                                        }
                                                        let _e9856_ = phi_1102_;
                                                        let _e9858_ = bitcast<f32>(select(_e9851_, 0u, _e9856_));
                                                        let _e9859_ = (_e9342_ & 3u);
                                                        switch bitcast<i32>(_e9859_) {
                                                            case 0: {
                                                                phi_1118_ = vec4<f32>(_e9858_, _e9340_.y, _e9340_.z, _e9340_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1118_ = vec4<f32>(_e9340_.x, _e9858_, _e9340_.z, _e9340_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1118_ = vec4<f32>(_e9340_.x, _e9340_.y, _e9858_, _e9340_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1118_ = vec4<f32>(_e9340_.x, _e9340_.y, _e9340_.z, _e9858_);
                                                                break;
                                                            }
                                                        }
                                                        let _e9882_ = phi_1118_;
                                                        let _e9883_ = bitcast<u32>(_e9787_);
                                                        let _e9884_ = (_e9883_ & 2139095040u);
                                                        if (_e9884_ == 2139095040u) {
                                                            phi_1129_ = true;
                                                        } else {
                                                            phi_1129_ = (_e9884_ == 0u);
                                                        }
                                                        let _e9888_ = phi_1129_;
                                                        let _e9890_ = bitcast<f32>(select(_e9883_, 0u, _e9888_));
                                                        switch bitcast<i32>(_e9859_) {
                                                            case 0: {
                                                                phi_1145_ = vec4<f32>(_e9890_, _e9338_.y, _e9338_.z, _e9338_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1145_ = vec4<f32>(_e9338_.x, _e9890_, _e9338_.z, _e9338_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1145_ = vec4<f32>(_e9338_.x, _e9338_.y, _e9890_, _e9338_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1145_ = vec4<f32>(_e9338_.x, _e9338_.y, _e9338_.z, _e9890_);
                                                                break;
                                                            }
                                                        }
                                                        let _e9913_ = phi_1145_;
                                                        phi_1200_ = _e9334_;
                                                        phi_1201_ = _e9336_;
                                                        phi_1202_ = _e9913_;
                                                        phi_1203_ = _e9882_;
                                                    } else {
                                                        let _e9788_ = bitcast<u32>(_e9783_);
                                                        let _e9789_ = (_e9788_ & 2139095040u);
                                                        if (_e9789_ == 2139095040u) {
                                                            phi_1156_ = true;
                                                        } else {
                                                            phi_1156_ = (_e9789_ == 0u);
                                                        }
                                                        let _e9793_ = phi_1156_;
                                                        let _e9795_ = bitcast<f32>(select(_e9788_, 0u, _e9793_));
                                                        let _e9796_ = (_e9342_ & 3u);
                                                        switch bitcast<i32>(_e9796_) {
                                                            case 0: {
                                                                phi_1172_ = vec4<f32>(_e9795_, _e9336_.y, _e9336_.z, _e9336_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1172_ = vec4<f32>(_e9336_.x, _e9795_, _e9336_.z, _e9336_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1172_ = vec4<f32>(_e9336_.x, _e9336_.y, _e9795_, _e9336_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1172_ = vec4<f32>(_e9336_.x, _e9336_.y, _e9336_.z, _e9795_);
                                                                break;
                                                            }
                                                        }
                                                        let _e9819_ = phi_1172_;
                                                        let _e9820_ = bitcast<u32>(_e9787_);
                                                        let _e9821_ = (_e9820_ & 2139095040u);
                                                        if (_e9821_ == 2139095040u) {
                                                            phi_1183_ = true;
                                                        } else {
                                                            phi_1183_ = (_e9821_ == 0u);
                                                        }
                                                        let _e9825_ = phi_1183_;
                                                        let _e9827_ = bitcast<f32>(select(_e9820_, 0u, _e9825_));
                                                        switch bitcast<i32>(_e9796_) {
                                                            case 0: {
                                                                phi_1199_ = vec4<f32>(_e9827_, _e9334_.y, _e9334_.z, _e9334_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1199_ = vec4<f32>(_e9334_.x, _e9827_, _e9334_.z, _e9334_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1199_ = vec4<f32>(_e9334_.x, _e9334_.y, _e9827_, _e9334_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1199_ = vec4<f32>(_e9334_.x, _e9334_.y, _e9334_.z, _e9827_);
                                                                break;
                                                            }
                                                        }
                                                        let _e9850_ = phi_1199_;
                                                        phi_1200_ = _e9850_;
                                                        phi_1201_ = _e9819_;
                                                        phi_1202_ = _e9338_;
                                                        phi_1203_ = _e9340_;
                                                    }
                                                    let _e9915_ = phi_1200_;
                                                    let _e9917_ = phi_1201_;
                                                    let _e9919_ = phi_1202_;
                                                    let _e9921_ = phi_1203_;
                                                    phi_1204_ = _e9915_;
                                                    phi_1205_ = _e9917_;
                                                    phi_1206_ = _e9919_;
                                                    phi_1207_ = _e9921_;
                                                } else {
                                                    phi_1204_ = _e9334_;
                                                    phi_1205_ = _e9336_;
                                                    phi_1206_ = _e9338_;
                                                    phi_1207_ = _e9340_;
                                                }
                                                let _e9923_ = phi_1204_;
                                                let _e9925_ = phi_1205_;
                                                let _e9927_ = phi_1206_;
                                                let _e9929_ = phi_1207_;
                                                phi_20195_ = _e9649_;
                                                phi_293_ = _e9923_;
                                                phi_296_ = _e9925_;
                                                phi_298_ = _e9927_;
                                                phi_300_ = _e9929_;
                                                phi_302_ = (_e9342_ + 1u);
                                            } else {
                                                phi_20195_ = _e9332_;
                                                phi_293_ = vec4<f32>();
                                                phi_296_ = vec4<f32>();
                                                phi_298_ = vec4<f32>();
                                                phi_300_ = vec4<f32>();
                                                phi_302_ = u32();
                                            }
                                            let _e9932_ = phi_20195_;
                                            let _e9934_ = phi_293_;
                                            let _e9936_ = phi_296_;
                                            let _e9938_ = phi_298_;
                                            let _e9940_ = phi_300_;
                                            let _e9942_ = phi_302_;
                                            phi_20181_ = _e9932_;
                                            phi_292_ = _e9934_;
                                            phi_295_ = _e9936_;
                                            phi_297_ = _e9938_;
                                            phi_299_ = _e9940_;
                                            phi_301_ = _e9942_;
                                            phi_20194_ = _e9932_;
                                            if !(_e9343_) {
                                                break;
                                            }
                                        }
                                        let _e9945_ = phi_20194_;
                                        phi_20219_ = _e9945_;
                                        if _e9945_ {
                                            break;
                                        }
                                        phi_20220_ = _e9945_;
                                        let _e11161_ = local_111_;
                                        phi_275_ = _e11161_;
                                        let _e11164_ = local_112_;
                                        phi_278_ = _e11164_;
                                        let _e11167_ = local_113_;
                                        phi_280_ = _e11167_;
                                        let _e11170_ = local_114_;
                                        phi_282_ = _e11170_;
                                        phi_284_ = (_e9329_ + 1u);
                                    } else {
                                        phi_20220_ = _e9319_;
                                        phi_275_ = vec4<f32>();
                                        phi_278_ = vec4<f32>();
                                        phi_280_ = vec4<f32>();
                                        phi_282_ = vec4<f32>();
                                        phi_284_ = u32();
                                    }
                                    let _e9948_ = phi_20220_;
                                    let _e9950_ = phi_275_;
                                    let _e9952_ = phi_278_;
                                    let _e9954_ = phi_280_;
                                    let _e9956_ = phi_282_;
                                    let _e9958_ = phi_284_;
                                    phi_20182_ = _e9948_;
                                    phi_274_ = _e9950_;
                                    phi_277_ = _e9952_;
                                    phi_279_ = _e9954_;
                                    phi_281_ = _e9956_;
                                    phi_283_ = _e9958_;
                                    phi_20219_ = _e9948_;
                                    if !(_e9330_) {
                                        break;
                                    }
                                }
                                let _e9961_ = phi_20219_;
                                if _e9961_ {
                                    break;
                                }
                                if (_e105_ == 0u) {
                                    if _e9290_ {
                                        if _e9290_ {
                                        } else {
                                            break;
                                        }
                                        let _e9966_ = local_107_;
                                        tile_adj_boundaries.member[_e9289_] = _e9966_;
                                    }
                                    if _e9297_ {
                                        if _e9297_ {
                                        } else {
                                            break;
                                        }
                                        let _e9970_ = local_108_;
                                        tile_adj_boundaries.member[_e9296_] = _e9970_;
                                    }
                                    if _e131_ {
                                    } else {
                                        if _e9304_ {
                                            if _e9304_ {
                                            } else {
                                                break;
                                            }
                                            let _e9974_ = local_109_;
                                            tile_adj_boundaries.member[_e9303_] = _e9974_;
                                        }
                                        if _e9311_ {
                                            if _e9311_ {
                                            } else {
                                                break;
                                            }
                                            let _e9978_ = local_110_;
                                            tile_adj_boundaries.member[_e9310_] = _e9978_;
                                        }
                                    }
                                }
                            } else {
                                let _e138_ = uniforms.member.member_4_;
                                let _e140_ = (_e138_ + _e86_.x);
                                if (_e140_ >= _e119_) {
                                } else {
                                    let _e142_ = (_e125_ * 20u);
                                    let _e143_ = (_e142_ < _e93_);
                                    if _e143_ {
                                        if _e143_ {
                                        } else {
                                            break;
                                        }
                                        let _e146_ = stage_params.member[_e142_];
                                        phi_1282_ = _e146_;
                                    } else {
                                        phi_1282_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e148_ = phi_1282_;
                                    let _e149_ = (_e142_ + 1u);
                                    let _e150_ = (_e149_ < _e93_);
                                    if _e150_ {
                                        if _e150_ {
                                        } else {
                                            break;
                                        }
                                        let _e153_ = stage_params.member[_e149_];
                                        phi_1295_ = _e153_;
                                    } else {
                                        phi_1295_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e155_ = phi_1295_;
                                    let _e156_ = (_e142_ + 2u);
                                    let _e157_ = (_e156_ < _e93_);
                                    if _e157_ {
                                        if _e157_ {
                                        } else {
                                            break;
                                        }
                                        let _e160_ = stage_params.member[_e156_];
                                        phi_1308_ = _e160_;
                                    } else {
                                        phi_1308_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e162_ = phi_1308_;
                                    let _e163_ = (_e142_ + 3u);
                                    let _e164_ = (_e163_ < _e93_);
                                    if _e164_ {
                                        if _e164_ {
                                        } else {
                                            break;
                                        }
                                        let _e167_ = stage_params.member[_e163_];
                                        phi_1321_ = _e167_;
                                    } else {
                                        phi_1321_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e169_ = phi_1321_;
                                    let _e170_ = (_e142_ + 4u);
                                    let _e171_ = (_e170_ < _e93_);
                                    if _e171_ {
                                        if _e171_ {
                                        } else {
                                            break;
                                        }
                                        let _e174_ = stage_params.member[_e170_];
                                        phi_1334_ = _e174_;
                                    } else {
                                        phi_1334_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e176_ = phi_1334_;
                                    let _e177_ = (_e142_ + 5u);
                                    let _e178_ = (_e177_ < _e93_);
                                    if _e178_ {
                                        if _e178_ {
                                        } else {
                                            break;
                                        }
                                        let _e181_ = stage_params.member[_e177_];
                                        phi_1347_ = _e181_;
                                    } else {
                                        phi_1347_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e183_ = phi_1347_;
                                    let _e184_ = (_e142_ + 6u);
                                    let _e185_ = (_e184_ < _e93_);
                                    if _e185_ {
                                        if _e185_ {
                                        } else {
                                            break;
                                        }
                                        let _e188_ = stage_params.member[_e184_];
                                        phi_1360_ = _e188_;
                                    } else {
                                        phi_1360_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e190_ = phi_1360_;
                                    let _e191_ = (_e142_ + 7u);
                                    let _e192_ = (_e191_ < _e93_);
                                    if _e192_ {
                                        if _e192_ {
                                        } else {
                                            break;
                                        }
                                        let _e195_ = stage_params.member[_e191_];
                                        phi_1373_ = _e195_;
                                    } else {
                                        phi_1373_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e197_ = phi_1373_;
                                    let _e198_ = (_e142_ + 8u);
                                    let _e199_ = (_e198_ < _e93_);
                                    if _e199_ {
                                        if _e199_ {
                                        } else {
                                            break;
                                        }
                                        let _e202_ = stage_params.member[_e198_];
                                        phi_1386_ = _e202_;
                                    } else {
                                        phi_1386_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e204_ = phi_1386_;
                                    let _e205_ = (_e142_ + 9u);
                                    let _e206_ = (_e205_ < _e93_);
                                    if _e206_ {
                                        if _e206_ {
                                        } else {
                                            break;
                                        }
                                        let _e209_ = stage_params.member[_e205_];
                                        phi_1399_ = _e209_;
                                    } else {
                                        phi_1399_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e211_ = phi_1399_;
                                    let _e212_ = (_e142_ + 10u);
                                    let _e213_ = (_e212_ < _e93_);
                                    if _e213_ {
                                        if _e213_ {
                                        } else {
                                            break;
                                        }
                                        let _e216_ = stage_params.member[_e212_];
                                        phi_1412_ = _e216_;
                                    } else {
                                        phi_1412_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e218_ = phi_1412_;
                                    let _e219_ = (_e142_ + 11u);
                                    let _e220_ = (_e219_ < _e93_);
                                    if _e220_ {
                                        if _e220_ {
                                        } else {
                                            break;
                                        }
                                        let _e223_ = stage_params.member[_e219_];
                                        phi_1425_ = _e223_;
                                    } else {
                                        phi_1425_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e225_ = phi_1425_;
                                    let _e226_ = (_e142_ + 12u);
                                    let _e227_ = (_e226_ < _e93_);
                                    if _e227_ {
                                        if _e227_ {
                                        } else {
                                            break;
                                        }
                                        let _e230_ = stage_params.member[_e226_];
                                        phi_1438_ = _e230_;
                                    } else {
                                        phi_1438_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e232_ = phi_1438_;
                                    let _e234_ = (_e142_ + 13u);
                                    let _e235_ = (_e234_ < _e93_);
                                    if _e235_ {
                                        if _e235_ {
                                        } else {
                                            break;
                                        }
                                        let _e238_ = stage_params.member[_e234_];
                                        phi_1452_ = _e238_;
                                    } else {
                                        phi_1452_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e240_ = phi_1452_;
                                    let _e241_ = (_e142_ + 14u);
                                    let _e242_ = (_e241_ < _e93_);
                                    if _e242_ {
                                        if _e242_ {
                                        } else {
                                            break;
                                        }
                                        let _e245_ = stage_params.member[_e241_];
                                        phi_1465_ = _e245_;
                                    } else {
                                        phi_1465_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e247_ = phi_1465_;
                                    let _e248_ = (_e142_ + 15u);
                                    let _e249_ = (_e248_ < _e93_);
                                    if _e249_ {
                                        if _e249_ {
                                        } else {
                                            break;
                                        }
                                        let _e252_ = stage_params.member[_e248_];
                                        phi_1478_ = _e252_;
                                    } else {
                                        phi_1478_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e254_ = phi_1478_;
                                    let _e255_ = (_e142_ + 16u);
                                    let _e256_ = (_e255_ < _e93_);
                                    if _e256_ {
                                        if _e256_ {
                                        } else {
                                            break;
                                        }
                                        let _e259_ = stage_params.member[_e255_];
                                        phi_1491_ = _e259_;
                                    } else {
                                        phi_1491_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e261_ = phi_1491_;
                                    let _e262_ = (_e142_ + 17u);
                                    let _e263_ = (_e262_ < _e93_);
                                    if _e263_ {
                                        if _e263_ {
                                        } else {
                                            break;
                                        }
                                        let _e266_ = stage_params.member[_e262_];
                                        phi_1504_ = _e266_;
                                    } else {
                                        phi_1504_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e268_ = phi_1504_;
                                    let _e269_ = (_e142_ + 18u);
                                    let _e270_ = (_e269_ < _e93_);
                                    if _e270_ {
                                        if _e270_ {
                                        } else {
                                            break;
                                        }
                                        let _e273_ = stage_params.member[_e269_];
                                        phi_1517_ = _e273_;
                                    } else {
                                        phi_1517_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e275_ = phi_1517_;
                                    let _e279_ = ((_e129_ & 4u) != 0u);
                                    let _e282_ = uniforms.member.member_6_;
                                    let _e283_ = select(2u, 1u, _e131_);
                                    let _e284_ = select(4u, 2u, _e131_);
                                    let _e286_ = (_e140_ * 256u);
                                    let _e287_ = (_e286_ + _e105_);
                                    let _e288_ = (_e287_ < _e116_);
                                    if (_e286_ >= _e116_) {
                                        phi_1567_ = 0u;
                                    } else {
                                        let _e290_ = (_e116_ - _e286_);
                                        phi_1567_ = select(_e290_, 256u, (_e290_ > 256u));
                                    }
                                    let _e294_ = phi_1567_;
                                    let _e296_ = ((_e125_ * _e116_) + _e287_);
                                    let _e297_ = (_e126_ * _e116_);
                                    if _e288_ {
                                        if (_e282_ == 0u) {
                                            let _e391_ = (((_e86_.z * _e116_) + _e287_) * _e283_);
                                            let _e392_ = (_e391_ < _e89_);
                                            if _e392_ {
                                                if _e392_ {
                                                } else {
                                                    break;
                                                }
                                                let _e395_ = inputs.member[_e391_];
                                                phi_1592_ = _e395_;
                                            } else {
                                                phi_1592_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e397_ = phi_1592_;
                                            if _e131_ {
                                                phi_1609_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e398_ = (_e391_ + 1u);
                                                let _e399_ = (_e398_ < _e89_);
                                                if _e399_ {
                                                    if _e399_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e402_ = inputs.member[_e398_];
                                                    phi_1608_ = _e402_;
                                                } else {
                                                    phi_1608_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e404_ = phi_1608_;
                                                phi_1609_ = _e404_;
                                            }
                                            let _e406_ = phi_1609_;
                                            if _e131_ {
                                                let _e613_ = bitcast<u32>(_e397_.x);
                                                let _e614_ = (_e613_ & 2139095040u);
                                                if (_e614_ == 2139095040u) {
                                                    phi_1624_ = true;
                                                } else {
                                                    phi_1624_ = (_e614_ == 0u);
                                                }
                                                let _e618_ = phi_1624_;
                                                let _e620_ = bitcast<f32>(select(_e613_, 0u, _e618_));
                                                let _e622_ = bitcast<u32>(_e397_.y);
                                                let _e623_ = (_e622_ & 2139095040u);
                                                if (_e623_ == 2139095040u) {
                                                    phi_1641_ = true;
                                                } else {
                                                    phi_1641_ = (_e623_ == 0u);
                                                }
                                                let _e627_ = phi_1641_;
                                                let _e629_ = bitcast<f32>(select(_e622_, 0u, _e627_));
                                                let _e631_ = bitcast<u32>(_e397_.z);
                                                let _e632_ = (_e631_ & 2139095040u);
                                                if (_e632_ == 2139095040u) {
                                                    phi_1658_ = true;
                                                } else {
                                                    phi_1658_ = (_e632_ == 0u);
                                                }
                                                let _e636_ = phi_1658_;
                                                let _e638_ = bitcast<f32>(select(_e631_, 0u, _e636_));
                                                let _e671_ = bitcast<u32>((((_e240_.x * _e620_) + (_e254_.x * _e629_)) + (_e268_.x * _e638_)));
                                                let _e672_ = (_e671_ & 2139095040u);
                                                if (_e672_ == 2139095040u) {
                                                    phi_1706_ = true;
                                                } else {
                                                    phi_1706_ = (_e672_ == 0u);
                                                }
                                                let _e676_ = phi_1706_;
                                                let _e679_ = bitcast<u32>((((_e240_.y * _e620_) + (_e254_.y * _e629_)) + (_e268_.y * _e638_)));
                                                let _e680_ = (_e679_ & 2139095040u);
                                                if (_e680_ == 2139095040u) {
                                                    phi_1722_ = true;
                                                } else {
                                                    phi_1722_ = (_e680_ == 0u);
                                                }
                                                let _e684_ = phi_1722_;
                                                let _e687_ = bitcast<u32>((((_e240_.z * _e620_) + (_e254_.z * _e629_)) + (_e268_.z * _e638_)));
                                                let _e688_ = (_e687_ & 2139095040u);
                                                if (_e688_ == 2139095040u) {
                                                    phi_1738_ = true;
                                                } else {
                                                    phi_1738_ = (_e688_ == 0u);
                                                }
                                                let _e692_ = phi_1738_;
                                                let _e695_ = bitcast<u32>((((_e240_.w * _e620_) + (_e254_.w * _e629_)) + (_e268_.w * _e638_)));
                                                let _e696_ = (_e695_ & 2139095040u);
                                                if (_e696_ == 2139095040u) {
                                                    phi_1754_ = true;
                                                } else {
                                                    phi_1754_ = (_e696_ == 0u);
                                                }
                                                let _e700_ = phi_1754_;
                                                let _e703_ = vec4<f32>(bitcast<f32>(select(_e671_, 0u, _e676_)), bitcast<f32>(select(_e679_, 0u, _e684_)), bitcast<f32>(select(_e687_, 0u, _e692_)), bitcast<f32>(select(_e695_, 0u, _e700_)));
                                                phi_2079_ = type_20_(_e703_, _e703_);
                                            } else {
                                                let _e408_ = bitcast<u32>(_e397_.x);
                                                let _e409_ = (_e408_ & 2139095040u);
                                                if (_e409_ == 2139095040u) {
                                                    phi_1773_ = true;
                                                } else {
                                                    phi_1773_ = (_e409_ == 0u);
                                                }
                                                let _e413_ = phi_1773_;
                                                let _e415_ = bitcast<f32>(select(_e408_, 0u, _e413_));
                                                let _e417_ = bitcast<u32>(_e397_.y);
                                                let _e418_ = (_e417_ & 2139095040u);
                                                if (_e418_ == 2139095040u) {
                                                    phi_1790_ = true;
                                                } else {
                                                    phi_1790_ = (_e418_ == 0u);
                                                }
                                                let _e422_ = phi_1790_;
                                                let _e424_ = bitcast<f32>(select(_e417_, 0u, _e422_));
                                                let _e426_ = bitcast<u32>(_e397_.z);
                                                let _e427_ = (_e426_ & 2139095040u);
                                                if (_e427_ == 2139095040u) {
                                                    phi_1807_ = true;
                                                } else {
                                                    phi_1807_ = (_e427_ == 0u);
                                                }
                                                let _e431_ = phi_1807_;
                                                let _e433_ = bitcast<f32>(select(_e426_, 0u, _e431_));
                                                let _e435_ = bitcast<u32>(_e397_.w);
                                                let _e436_ = (_e435_ & 2139095040u);
                                                if (_e436_ == 2139095040u) {
                                                    phi_1824_ = true;
                                                } else {
                                                    phi_1824_ = (_e436_ == 0u);
                                                }
                                                let _e440_ = phi_1824_;
                                                let _e442_ = bitcast<f32>(select(_e435_, 0u, _e440_));
                                                let _e444_ = bitcast<u32>(_e406_.x);
                                                let _e445_ = (_e444_ & 2139095040u);
                                                if (_e445_ == 2139095040u) {
                                                    phi_1841_ = true;
                                                } else {
                                                    phi_1841_ = (_e445_ == 0u);
                                                }
                                                let _e449_ = phi_1841_;
                                                let _e451_ = bitcast<f32>(select(_e444_, 0u, _e449_));
                                                let _e453_ = bitcast<u32>(_e406_.y);
                                                let _e454_ = (_e453_ & 2139095040u);
                                                if (_e454_ == 2139095040u) {
                                                    phi_1858_ = true;
                                                } else {
                                                    phi_1858_ = (_e454_ == 0u);
                                                }
                                                let _e458_ = phi_1858_;
                                                let _e460_ = bitcast<f32>(select(_e453_, 0u, _e458_));
                                                let _e462_ = (0.5f * (_e415_ + _e424_));
                                                let _e464_ = (0.5f * (_e415_ - _e424_));
                                                let _e466_ = (0.5f * (_e433_ + _e442_));
                                                let _e468_ = (0.5f * (_e433_ - _e442_));
                                                let _e470_ = (0.5f * (_e451_ + _e460_));
                                                let _e472_ = (0.5f * (_e451_ - _e460_));
                                                let _e501_ = (((_e240_.x * _e462_) + (_e254_.x * _e466_)) + (_e268_.x * _e470_));
                                                let _e502_ = (((_e240_.y * _e462_) + (_e254_.y * _e466_)) + (_e268_.y * _e470_));
                                                let _e503_ = (((_e240_.z * _e462_) + (_e254_.z * _e466_)) + (_e268_.z * _e470_));
                                                let _e504_ = (((_e240_.w * _e462_) + (_e254_.w * _e466_)) + (_e268_.w * _e470_));
                                                let _e533_ = (((_e247_.x * _e464_) + (_e261_.x * _e468_)) + (_e275_.x * _e472_));
                                                let _e534_ = (((_e247_.y * _e464_) + (_e261_.y * _e468_)) + (_e275_.y * _e472_));
                                                let _e535_ = (((_e247_.z * _e464_) + (_e261_.z * _e468_)) + (_e275_.z * _e472_));
                                                let _e536_ = (((_e247_.w * _e464_) + (_e261_.w * _e468_)) + (_e275_.w * _e472_));
                                                let _e541_ = bitcast<u32>((_e501_ + _e533_));
                                                let _e542_ = (_e541_ & 2139095040u);
                                                if (_e542_ == 2139095040u) {
                                                    phi_1954_ = true;
                                                } else {
                                                    phi_1954_ = (_e542_ == 0u);
                                                }
                                                let _e546_ = phi_1954_;
                                                let _e549_ = bitcast<u32>((_e502_ + _e534_));
                                                let _e550_ = (_e549_ & 2139095040u);
                                                if (_e550_ == 2139095040u) {
                                                    phi_1970_ = true;
                                                } else {
                                                    phi_1970_ = (_e550_ == 0u);
                                                }
                                                let _e554_ = phi_1970_;
                                                let _e557_ = bitcast<u32>((_e503_ + _e535_));
                                                let _e558_ = (_e557_ & 2139095040u);
                                                if (_e558_ == 2139095040u) {
                                                    phi_1986_ = true;
                                                } else {
                                                    phi_1986_ = (_e558_ == 0u);
                                                }
                                                let _e562_ = phi_1986_;
                                                let _e565_ = bitcast<u32>((_e504_ + _e536_));
                                                let _e566_ = (_e565_ & 2139095040u);
                                                if (_e566_ == 2139095040u) {
                                                    phi_2002_ = true;
                                                } else {
                                                    phi_2002_ = (_e566_ == 0u);
                                                }
                                                let _e570_ = phi_2002_;
                                                let _e578_ = bitcast<u32>((_e501_ - _e533_));
                                                let _e579_ = (_e578_ & 2139095040u);
                                                if (_e579_ == 2139095040u) {
                                                    phi_2023_ = true;
                                                } else {
                                                    phi_2023_ = (_e579_ == 0u);
                                                }
                                                let _e583_ = phi_2023_;
                                                let _e586_ = bitcast<u32>((_e502_ - _e534_));
                                                let _e587_ = (_e586_ & 2139095040u);
                                                if (_e587_ == 2139095040u) {
                                                    phi_2039_ = true;
                                                } else {
                                                    phi_2039_ = (_e587_ == 0u);
                                                }
                                                let _e591_ = phi_2039_;
                                                let _e594_ = bitcast<u32>((_e503_ - _e535_));
                                                let _e595_ = (_e594_ & 2139095040u);
                                                if (_e595_ == 2139095040u) {
                                                    phi_2055_ = true;
                                                } else {
                                                    phi_2055_ = (_e595_ == 0u);
                                                }
                                                let _e599_ = phi_2055_;
                                                let _e602_ = bitcast<u32>((_e504_ - _e536_));
                                                let _e603_ = (_e602_ & 2139095040u);
                                                if (_e603_ == 2139095040u) {
                                                    phi_2071_ = true;
                                                } else {
                                                    phi_2071_ = (_e603_ == 0u);
                                                }
                                                let _e607_ = phi_2071_;
                                                phi_2079_ = type_20_(vec4<f32>(bitcast<f32>(select(_e541_, 0u, _e546_)), bitcast<f32>(select(_e549_, 0u, _e554_)), bitcast<f32>(select(_e557_, 0u, _e562_)), bitcast<f32>(select(_e565_, 0u, _e570_))), vec4<f32>(bitcast<f32>(select(_e578_, 0u, _e583_)), bitcast<f32>(select(_e586_, 0u, _e591_)), bitcast<f32>(select(_e594_, 0u, _e599_)), bitcast<f32>(select(_e602_, 0u, _e607_))));
                                            }
                                            let _e706_ = phi_2079_;
                                            phi_2250_ = _e706_.member_1_;
                                            phi_2251_ = _e706_.member;
                                            phi_2252_ = _e406_;
                                            phi_2253_ = _e397_;
                                        } else {
                                            let _e299_ = (_e296_ * _e283_);
                                            let _e300_ = (_e299_ < _e89_);
                                            if _e300_ {
                                                if _e300_ {
                                                } else {
                                                    break;
                                                }
                                                let _e303_ = inputs.member[_e299_];
                                                phi_2094_ = _e303_;
                                            } else {
                                                phi_2094_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e305_ = phi_2094_;
                                            let _e307_ = bitcast<u32>(_e305_.x);
                                            let _e308_ = (_e307_ & 2139095040u);
                                            if (_e308_ == 2139095040u) {
                                                phi_2106_ = true;
                                            } else {
                                                phi_2106_ = (_e308_ == 0u);
                                            }
                                            let _e312_ = phi_2106_;
                                            let _e316_ = bitcast<u32>(_e305_.y);
                                            let _e317_ = (_e316_ & 2139095040u);
                                            if (_e317_ == 2139095040u) {
                                                phi_2123_ = true;
                                            } else {
                                                phi_2123_ = (_e317_ == 0u);
                                            }
                                            let _e321_ = phi_2123_;
                                            let _e325_ = bitcast<u32>(_e305_.z);
                                            let _e326_ = (_e325_ & 2139095040u);
                                            if (_e326_ == 2139095040u) {
                                                phi_2140_ = true;
                                            } else {
                                                phi_2140_ = (_e326_ == 0u);
                                            }
                                            let _e330_ = phi_2140_;
                                            let _e334_ = bitcast<u32>(_e305_.w);
                                            let _e335_ = (_e334_ & 2139095040u);
                                            if (_e335_ == 2139095040u) {
                                                phi_2157_ = true;
                                            } else {
                                                phi_2157_ = (_e335_ == 0u);
                                            }
                                            let _e339_ = phi_2157_;
                                            if _e131_ {
                                                phi_2249_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e343_ = (_e299_ + 1u);
                                                let _e344_ = (_e343_ < _e89_);
                                                if _e344_ {
                                                    if _e344_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e347_ = inputs.member[_e343_];
                                                    phi_2179_ = _e347_;
                                                } else {
                                                    phi_2179_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e349_ = phi_2179_;
                                                let _e351_ = bitcast<u32>(_e349_.x);
                                                let _e352_ = (_e351_ & 2139095040u);
                                                if (_e352_ == 2139095040u) {
                                                    phi_2191_ = true;
                                                } else {
                                                    phi_2191_ = (_e352_ == 0u);
                                                }
                                                let _e356_ = phi_2191_;
                                                let _e360_ = bitcast<u32>(_e349_.y);
                                                let _e361_ = (_e360_ & 2139095040u);
                                                if (_e361_ == 2139095040u) {
                                                    phi_2208_ = true;
                                                } else {
                                                    phi_2208_ = (_e361_ == 0u);
                                                }
                                                let _e365_ = phi_2208_;
                                                let _e369_ = bitcast<u32>(_e349_.z);
                                                let _e370_ = (_e369_ & 2139095040u);
                                                if (_e370_ == 2139095040u) {
                                                    phi_2225_ = true;
                                                } else {
                                                    phi_2225_ = (_e370_ == 0u);
                                                }
                                                let _e374_ = phi_2225_;
                                                let _e378_ = bitcast<u32>(_e349_.w);
                                                let _e379_ = (_e378_ & 2139095040u);
                                                if (_e379_ == 2139095040u) {
                                                    phi_2242_ = true;
                                                } else {
                                                    phi_2242_ = (_e379_ == 0u);
                                                }
                                                let _e383_ = phi_2242_;
                                                phi_2249_ = vec4<f32>(bitcast<f32>(select(_e351_, 0u, _e356_)), bitcast<f32>(select(_e360_, 0u, _e365_)), bitcast<f32>(select(_e369_, 0u, _e374_)), bitcast<f32>(select(_e378_, 0u, _e383_)));
                                            }
                                            let _e388_ = phi_2249_;
                                            phi_2250_ = _e388_;
                                            phi_2251_ = vec4<f32>(bitcast<f32>(select(_e307_, 0u, _e312_)), bitcast<f32>(select(_e316_, 0u, _e321_)), bitcast<f32>(select(_e325_, 0u, _e330_)), bitcast<f32>(select(_e334_, 0u, _e339_)));
                                            phi_2252_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2253_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e710_ = phi_2250_;
                                        let _e712_ = phi_2251_;
                                        let _e714_ = phi_2252_;
                                        let _e716_ = phi_2253_;
                                        phi_2254_ = _e710_;
                                        phi_2255_ = _e712_;
                                        phi_2256_ = _e714_;
                                        phi_2257_ = _e716_;
                                    } else {
                                        phi_2254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2255_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2256_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2257_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e718_ = phi_2254_;
                                    let _e720_ = phi_2255_;
                                    let _e722_ = phi_2256_;
                                    let _e724_ = phi_2257_;
                                    if _e288_ {
                                        if _e279_ {
                                            let _e725_ = (_e296_ * _e284_);
                                            if _e131_ {
                                                let _e753_ = (_e725_ < _e91_);
                                                if _e753_ {
                                                    if _e753_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e756_ = mod_inputs.member[_e725_];
                                                    phi_2279_ = _e756_;
                                                } else {
                                                    phi_2279_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e758_ = phi_2279_;
                                                let _e759_ = (_e725_ + 1u);
                                                let _e760_ = (_e759_ < _e91_);
                                                if _e760_ {
                                                    if _e760_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e763_ = mod_inputs.member[_e759_];
                                                    phi_2292_ = _e763_;
                                                } else {
                                                    phi_2292_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e765_ = phi_2292_;
                                                phi_2344_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2345_ = _e765_;
                                                phi_2346_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2347_ = _e758_;
                                            } else {
                                                let _e726_ = (_e725_ < _e91_);
                                                if _e726_ {
                                                    if _e726_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e729_ = mod_inputs.member[_e725_];
                                                    phi_2304_ = _e729_;
                                                } else {
                                                    phi_2304_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e731_ = phi_2304_;
                                                let _e732_ = (_e725_ + 1u);
                                                let _e733_ = (_e732_ < _e91_);
                                                if _e733_ {
                                                    if _e733_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e736_ = mod_inputs.member[_e732_];
                                                    phi_2317_ = _e736_;
                                                } else {
                                                    phi_2317_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e738_ = phi_2317_;
                                                let _e739_ = (_e725_ + 2u);
                                                let _e740_ = (_e739_ < _e91_);
                                                if _e740_ {
                                                    if _e740_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e743_ = mod_inputs.member[_e739_];
                                                    phi_2330_ = _e743_;
                                                } else {
                                                    phi_2330_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e745_ = phi_2330_;
                                                let _e746_ = (_e725_ + 3u);
                                                let _e747_ = (_e746_ < _e91_);
                                                if _e747_ {
                                                    if _e747_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e750_ = mod_inputs.member[_e746_];
                                                    phi_2343_ = _e750_;
                                                } else {
                                                    phi_2343_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e752_ = phi_2343_;
                                                phi_2344_ = _e752_;
                                                phi_2345_ = _e745_;
                                                phi_2346_ = _e738_;
                                                phi_2347_ = _e731_;
                                            }
                                            let _e767_ = phi_2344_;
                                            let _e769_ = phi_2345_;
                                            let _e771_ = phi_2346_;
                                            let _e773_ = phi_2347_;
                                            phi_2348_ = _e767_;
                                            phi_2349_ = _e769_;
                                            phi_2350_ = _e771_;
                                            phi_2351_ = _e773_;
                                        } else {
                                            phi_2348_ = vec4<f32>();
                                            phi_2349_ = vec4<f32>();
                                            phi_2350_ = vec4<f32>();
                                            phi_2351_ = vec4<f32>();
                                        }
                                        let _e775_ = phi_2348_;
                                        let _e777_ = phi_2349_;
                                        let _e779_ = phi_2350_;
                                        let _e781_ = phi_2351_;
                                        phi_2353_ = _e775_;
                                        phi_2354_ = _e777_;
                                        phi_2355_ = _e779_;
                                        phi_2356_ = _e781_;
                                        phi_2357_ = select(true, false, _e279_);
                                    } else {
                                        phi_2353_ = vec4<f32>();
                                        phi_2354_ = vec4<f32>();
                                        phi_2355_ = vec4<f32>();
                                        phi_2356_ = vec4<f32>();
                                        phi_2357_ = true;
                                    }
                                    let _e784_ = phi_2353_;
                                    let _e786_ = phi_2354_;
                                    let _e788_ = phi_2355_;
                                    let _e790_ = phi_2356_;
                                    let _e792_ = phi_2357_;
                                    let _e793_ = vec4(_e792_);
                                    let _e794_ = select(_e784_, vec4<f32>(0f, 0f, 0f, 0f), _e793_);
                                    let _e795_ = select(_e786_, vec4<f32>(0f, 0f, 0f, 0f), _e793_);
                                    let _e796_ = select(_e788_, vec4<f32>(0f, 0f, 0f, 0f), _e793_);
                                    let _e797_ = select(_e790_, vec4<f32>(0f, 0f, 0f, 0f), _e793_);
                                    let _e801_ = (((_e125_ * (_e119_ + 1u)) + _e140_) * 4u);
                                    let _e802_ = (_e801_ < _e95_);
                                    if _e802_ {
                                        if _e802_ {
                                        } else {
                                            break;
                                        }
                                        let _e805_ = tile_checkpoints.member[_e801_];
                                        phi_2380_ = _e805_;
                                    } else {
                                        phi_2380_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e807_ = phi_2380_;
                                    let _e808_ = (_e801_ + 1u);
                                    let _e809_ = (_e808_ < _e95_);
                                    if _e809_ {
                                        if _e809_ {
                                        } else {
                                            break;
                                        }
                                        let _e812_ = tile_checkpoints.member[_e808_];
                                        phi_2393_ = _e812_;
                                    } else {
                                        phi_2393_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e814_ = phi_2393_;
                                    let _e815_ = (_e801_ + 2u);
                                    let _e816_ = (_e815_ < _e95_);
                                    if _e816_ {
                                        if _e816_ {
                                        } else {
                                            break;
                                        }
                                        let _e819_ = tile_checkpoints.member[_e815_];
                                        phi_2406_ = _e819_;
                                    } else {
                                        phi_2406_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e821_ = phi_2406_;
                                    let _e822_ = (_e801_ + 3u);
                                    let _e823_ = (_e822_ < _e95_);
                                    if _e823_ {
                                        if _e823_ {
                                        } else {
                                            break;
                                        }
                                        let _e826_ = tile_checkpoints.member[_e822_];
                                        phi_2419_ = _e826_;
                                    } else {
                                        phi_2419_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e828_ = phi_2419_;
                                    phi_18782_ = false;
                                    phi_2421_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2424_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2426_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2428_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2430_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2432_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2434_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2436_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2438_ = 0u;
                                    loop {
                                        let _e830_ = phi_18782_;
                                        let _e832_ = phi_2421_;
                                        let _e834_ = phi_2424_;
                                        let _e836_ = phi_2426_;
                                        let _e838_ = phi_2428_;
                                        let _e840_ = phi_2430_;
                                        let _e842_ = phi_2432_;
                                        let _e844_ = phi_2434_;
                                        let _e846_ = phi_2436_;
                                        let _e848_ = phi_2438_;
                                        local = _e838_;
                                        local_1_ = _e838_;
                                        local_2_ = _e838_;
                                        local_3_ = _e838_;
                                        local_4_ = _e836_;
                                        local_5_ = _e836_;
                                        local_6_ = _e836_;
                                        local_7_ = _e836_;
                                        local_8_ = _e834_;
                                        local_9_ = _e834_;
                                        local_10_ = _e834_;
                                        local_11_ = _e834_;
                                        local_12_ = _e832_;
                                        local_13_ = _e832_;
                                        local_14_ = _e832_;
                                        local_15_ = _e832_;
                                        local_16_ = _e834_;
                                        local_17_ = _e834_;
                                        local_18_ = _e834_;
                                        local_19_ = _e834_;
                                        local_20_ = _e832_;
                                        local_21_ = _e832_;
                                        local_22_ = _e832_;
                                        local_23_ = _e832_;
                                        local_24_ = _e846_;
                                        local_25_ = _e846_;
                                        local_26_ = _e846_;
                                        local_27_ = _e846_;
                                        local_28_ = _e844_;
                                        local_29_ = _e844_;
                                        local_30_ = _e844_;
                                        local_31_ = _e844_;
                                        local_32_ = _e842_;
                                        local_33_ = _e842_;
                                        local_34_ = _e842_;
                                        local_35_ = _e842_;
                                        local_36_ = _e840_;
                                        local_37_ = _e840_;
                                        local_38_ = _e840_;
                                        local_39_ = _e840_;
                                        let _e849_ = (_e848_ < 4u);
                                        if _e849_ {
                                            let _e850_ = (_e848_ & 3u);
                                            switch bitcast<i32>(_e850_) {
                                                case 0: {
                                                    phi_2456_ = _e148_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2456_ = _e148_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2456_ = _e148_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2456_ = _e148_.w;
                                                    break;
                                                }
                                            }
                                            let _e857_ = phi_2456_;
                                            let _e858_ = bitcast<u32>(_e857_);
                                            let _e859_ = (_e858_ & 2139095040u);
                                            let _e860_ = (_e859_ == 2139095040u);
                                            if _e860_ {
                                                if ((_e858_ & 2147483647u) > 2139095040u) {
                                                    phi_2522_ = 0.00001f;
                                                } else {
                                                    if ((_e858_ & 2147483648u) == 0u) {
                                                        phi_2521_ = 64f;
                                                    } else {
                                                        phi_2521_ = 0.00001f;
                                                    }
                                                    let _e877_ = phi_2521_;
                                                    phi_2522_ = _e877_;
                                                }
                                                let _e879_ = phi_2522_;
                                                phi_2581_ = _e879_;
                                            } else {
                                                if (_e857_ < 0.00001f) {
                                                    phi_2580_ = 0.00001f;
                                                } else {
                                                    if (_e857_ > 64f) {
                                                        phi_2579_ = 64f;
                                                    } else {
                                                        if _e860_ {
                                                            phi_2573_ = true;
                                                        } else {
                                                            phi_2573_ = (_e859_ == 0u);
                                                        }
                                                        let _e865_ = phi_2573_;
                                                        phi_2579_ = bitcast<f32>(select(_e858_, 0u, _e865_));
                                                    }
                                                    let _e869_ = phi_2579_;
                                                    phi_2580_ = _e869_;
                                                }
                                                let _e871_ = phi_2580_;
                                                phi_2581_ = _e871_;
                                            }
                                            let _e881_ = phi_2581_;
                                            switch bitcast<i32>(_e850_) {
                                                case 0: {
                                                    phi_2592_ = _e155_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2592_ = _e155_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2592_ = _e155_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2592_ = _e155_.w;
                                                    break;
                                                }
                                            }
                                            let _e888_ = phi_2592_;
                                            let _e889_ = bitcast<u32>(_e888_);
                                            let _e890_ = (_e889_ & 2139095040u);
                                            let _e891_ = (_e890_ == 2139095040u);
                                            if _e891_ {
                                                if ((_e889_ & 2147483647u) > 2139095040u) {
                                                    phi_2658_ = 0f;
                                                } else {
                                                    if ((_e889_ & 2147483648u) == 0u) {
                                                        phi_2657_ = 8f;
                                                    } else {
                                                        phi_2657_ = 0f;
                                                    }
                                                    let _e908_ = phi_2657_;
                                                    phi_2658_ = _e908_;
                                                }
                                                let _e910_ = phi_2658_;
                                                phi_2717_ = _e910_;
                                            } else {
                                                if (_e888_ < 0f) {
                                                    phi_2716_ = 0f;
                                                } else {
                                                    if (_e888_ > 8f) {
                                                        phi_2715_ = 8f;
                                                    } else {
                                                        if _e891_ {
                                                            phi_2709_ = true;
                                                        } else {
                                                            phi_2709_ = (_e890_ == 0u);
                                                        }
                                                        let _e896_ = phi_2709_;
                                                        phi_2715_ = bitcast<f32>(select(_e889_, 0u, _e896_));
                                                    }
                                                    let _e900_ = phi_2715_;
                                                    phi_2716_ = _e900_;
                                                }
                                                let _e902_ = phi_2716_;
                                                phi_2717_ = _e902_;
                                            }
                                            let _e912_ = phi_2717_;
                                            switch bitcast<i32>(_e850_) {
                                                case 0: {
                                                    phi_2728_ = _e162_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2728_ = _e162_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2728_ = _e162_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2728_ = _e162_.w;
                                                    break;
                                                }
                                            }
                                            let _e919_ = phi_2728_;
                                            let _e920_ = bitcast<u32>(_e919_);
                                            let _e921_ = (_e920_ & 2139095040u);
                                            let _e922_ = (_e921_ == 2139095040u);
                                            if _e922_ {
                                                if ((_e920_ & 2147483647u) > 2139095040u) {
                                                    phi_2795_ = 0f;
                                                } else {
                                                    if ((_e920_ & 2147483648u) == 0u) {
                                                        phi_2794_ = 5f;
                                                    } else {
                                                        phi_2794_ = -5f;
                                                    }
                                                    let _e939_ = phi_2794_;
                                                    phi_2795_ = _e939_;
                                                }
                                                let _e941_ = phi_2795_;
                                                phi_2854_ = _e941_;
                                            } else {
                                                if (_e919_ < -5f) {
                                                    phi_2853_ = -5f;
                                                } else {
                                                    if (_e919_ > 5f) {
                                                        phi_2852_ = 5f;
                                                    } else {
                                                        if _e922_ {
                                                            phi_2846_ = true;
                                                        } else {
                                                            phi_2846_ = (_e921_ == 0u);
                                                        }
                                                        let _e927_ = phi_2846_;
                                                        phi_2852_ = bitcast<f32>(select(_e920_, 0u, _e927_));
                                                    }
                                                    let _e931_ = phi_2852_;
                                                    phi_2853_ = _e931_;
                                                }
                                                let _e933_ = phi_2853_;
                                                phi_2854_ = _e933_;
                                            }
                                            let _e943_ = phi_2854_;
                                            switch bitcast<i32>(_e850_) {
                                                case 0: {
                                                    phi_2865_ = _e169_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2865_ = _e169_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2865_ = _e169_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2865_ = _e169_.w;
                                                    break;
                                                }
                                            }
                                            let _e950_ = phi_2865_;
                                            let _e951_ = bitcast<u32>(_e950_);
                                            let _e952_ = (_e951_ & 2139095040u);
                                            let _e953_ = (_e952_ == 2139095040u);
                                            if _e953_ {
                                                if ((_e951_ & 2147483647u) > 2139095040u) {
                                                    phi_2932_ = 0f;
                                                } else {
                                                    if ((_e951_ & 2147483648u) == 0u) {
                                                        phi_2931_ = 5f;
                                                    } else {
                                                        phi_2931_ = -5f;
                                                    }
                                                    let _e970_ = phi_2931_;
                                                    phi_2932_ = _e970_;
                                                }
                                                let _e972_ = phi_2932_;
                                                phi_2991_ = _e972_;
                                            } else {
                                                if (_e950_ < -5f) {
                                                    phi_2990_ = -5f;
                                                } else {
                                                    if (_e950_ > 5f) {
                                                        phi_2989_ = 5f;
                                                    } else {
                                                        if _e953_ {
                                                            phi_2983_ = true;
                                                        } else {
                                                            phi_2983_ = (_e952_ == 0u);
                                                        }
                                                        let _e958_ = phi_2983_;
                                                        phi_2989_ = bitcast<f32>(select(_e951_, 0u, _e958_));
                                                    }
                                                    let _e962_ = phi_2989_;
                                                    phi_2990_ = _e962_;
                                                }
                                                let _e964_ = phi_2990_;
                                                phi_2991_ = _e964_;
                                            }
                                            let _e974_ = phi_2991_;
                                            switch bitcast<i32>(_e850_) {
                                                case 0: {
                                                    phi_3002_ = _e176_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3002_ = _e176_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3002_ = _e176_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3002_ = _e176_.w;
                                                    break;
                                                }
                                            }
                                            let _e981_ = phi_3002_;
                                            let _e982_ = bitcast<u32>(_e981_);
                                            let _e983_ = (_e982_ & 2139095040u);
                                            let _e984_ = (_e983_ == 2139095040u);
                                            if _e984_ {
                                                if ((_e982_ & 2147483647u) > 2139095040u) {
                                                    phi_3068_ = 0f;
                                                } else {
                                                    if ((_e982_ & 2147483648u) == 0u) {
                                                        phi_3067_ = 16f;
                                                    } else {
                                                        phi_3067_ = 0f;
                                                    }
                                                    let _e1001_ = phi_3067_;
                                                    phi_3068_ = _e1001_;
                                                }
                                                let _e1003_ = phi_3068_;
                                                phi_3127_ = _e1003_;
                                            } else {
                                                if (_e981_ < 0f) {
                                                    phi_3126_ = 0f;
                                                } else {
                                                    if (_e981_ > 16f) {
                                                        phi_3125_ = 16f;
                                                    } else {
                                                        if _e984_ {
                                                            phi_3119_ = true;
                                                        } else {
                                                            phi_3119_ = (_e983_ == 0u);
                                                        }
                                                        let _e989_ = phi_3119_;
                                                        phi_3125_ = bitcast<f32>(select(_e982_, 0u, _e989_));
                                                    }
                                                    let _e993_ = phi_3125_;
                                                    phi_3126_ = _e993_;
                                                }
                                                let _e995_ = phi_3126_;
                                                phi_3127_ = _e995_;
                                            }
                                            let _e1005_ = phi_3127_;
                                            if _e288_ {
                                                switch bitcast<i32>(_e850_) {
                                                    case 0: {
                                                        phi_3141_ = _e720_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3141_ = _e720_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3141_ = _e720_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3141_ = _e720_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1012_ = phi_3141_;
                                                phi_3142_ = _e1012_;
                                            } else {
                                                phi_3142_ = 0f;
                                            }
                                            let _e1014_ = phi_3142_;
                                            if _e288_ {
                                                if _e131_ {
                                                    phi_3160_ = f32();
                                                } else {
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_3159_ = _e718_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3159_ = _e718_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3159_ = _e718_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3159_ = _e718_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1021_ = phi_3159_;
                                                    phi_3160_ = _e1021_;
                                                }
                                                let _e1023_ = phi_3160_;
                                                phi_3161_ = _e1023_;
                                            } else {
                                                phi_3161_ = f32();
                                            }
                                            let _e1025_ = phi_3161_;
                                            let _e1027_ = select(_e1025_, 0f, select(true, _e131_, _e288_));
                                            if _e279_ {
                                                if (_e943_ == 0f) {
                                                    let _e1029_ = (_e974_ == 0f);
                                                    if _e1029_ {
                                                        phi_3179_ = (_e1005_ == 0f);
                                                    } else {
                                                        phi_3179_ = bool();
                                                    }
                                                    let _e1032_ = phi_3179_;
                                                    phi_3181_ = _e1032_;
                                                    phi_3182_ = select(true, false, _e1029_);
                                                } else {
                                                    phi_3181_ = bool();
                                                    phi_3182_ = true;
                                                }
                                                let _e1035_ = phi_3181_;
                                                let _e1037_ = phi_3182_;
                                                let _e1038_ = select(_e1035_, false, _e1037_);
                                                if _e1038_ {
                                                    phi_19129_ = _e830_;
                                                    phi_5817_ = vec4<f32>();
                                                    phi_5818_ = vec4<f32>();
                                                    phi_5819_ = vec4<f32>();
                                                    phi_5820_ = vec4<f32>();
                                                    phi_5821_ = vec4<f32>();
                                                    phi_5822_ = vec4<f32>();
                                                    phi_5823_ = vec4<f32>();
                                                    phi_5824_ = vec4<f32>();
                                                } else {
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_3200_ = _e797_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3200_ = _e797_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3200_ = _e797_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3200_ = _e797_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1045_ = phi_3200_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_3211_ = _e795_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3211_ = _e795_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3211_ = _e795_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3211_ = _e795_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1052_ = phi_3211_;
                                                    let _e1053_ = bitcast<u32>(_e1045_);
                                                    let _e1054_ = (_e1053_ & 2139095040u);
                                                    let _e1055_ = (_e1054_ == 2139095040u);
                                                    if _e1055_ {
                                                        if ((_e1053_ & 2147483647u) > 2139095040u) {
                                                            phi_3278_ = 0f;
                                                        } else {
                                                            if ((_e1053_ & 2147483648u) == 0u) {
                                                                phi_3277_ = 64f;
                                                            } else {
                                                                phi_3277_ = -64f;
                                                            }
                                                            let _e1072_ = phi_3277_;
                                                            phi_3278_ = _e1072_;
                                                        }
                                                        let _e1074_ = phi_3278_;
                                                        phi_3337_ = _e1074_;
                                                    } else {
                                                        if (_e1045_ < -64f) {
                                                            phi_3336_ = -64f;
                                                        } else {
                                                            if (_e1045_ > 64f) {
                                                                phi_3335_ = 64f;
                                                            } else {
                                                                if _e1055_ {
                                                                    phi_3329_ = true;
                                                                } else {
                                                                    phi_3329_ = (_e1054_ == 0u);
                                                                }
                                                                let _e1060_ = phi_3329_;
                                                                phi_3335_ = bitcast<f32>(select(_e1053_, 0u, _e1060_));
                                                            }
                                                            let _e1064_ = phi_3335_;
                                                            phi_3336_ = _e1064_;
                                                        }
                                                        let _e1066_ = phi_3336_;
                                                        phi_3337_ = _e1066_;
                                                    }
                                                    let _e1076_ = phi_3337_;
                                                    let _e1077_ = bitcast<u32>(_e1052_);
                                                    let _e1078_ = (_e1077_ & 2139095040u);
                                                    let _e1079_ = (_e1078_ == 2139095040u);
                                                    if _e1079_ {
                                                        if ((_e1077_ & 2147483647u) > 2139095040u) {
                                                            phi_3404_ = 0f;
                                                        } else {
                                                            if ((_e1077_ & 2147483648u) == 0u) {
                                                                phi_3403_ = 64f;
                                                            } else {
                                                                phi_3403_ = -64f;
                                                            }
                                                            let _e1096_ = phi_3403_;
                                                            phi_3404_ = _e1096_;
                                                        }
                                                        let _e1098_ = phi_3404_;
                                                        phi_3463_ = _e1098_;
                                                    } else {
                                                        if (_e1052_ < -64f) {
                                                            phi_3462_ = -64f;
                                                        } else {
                                                            if (_e1052_ > 64f) {
                                                                phi_3461_ = 64f;
                                                            } else {
                                                                if _e1079_ {
                                                                    phi_3455_ = true;
                                                                } else {
                                                                    phi_3455_ = (_e1078_ == 0u);
                                                                }
                                                                let _e1084_ = phi_3455_;
                                                                phi_3461_ = bitcast<f32>(select(_e1077_, 0u, _e1084_));
                                                            }
                                                            let _e1088_ = phi_3461_;
                                                            phi_3462_ = _e1088_;
                                                        }
                                                        let _e1090_ = phi_3462_;
                                                        phi_3463_ = _e1090_;
                                                    }
                                                    let _e1100_ = phi_3463_;
                                                    let _e1103_ = ((_e943_ * _e1076_) + (_e974_ * _e1100_));
                                                    let _e1105_ = select(-5f, _e1103_, (_e1103_ >= -5f));
                                                    let _e1107_ = select(5f, _e1105_, (_e1105_ <= 5f));
                                                    let _e1109_ = bitcast<u32>((_e1107_ + 12582912f));
                                                    let _e1113_ = (_e1107_ - f32((bitcast<i32>(_e1109_) - 1262485504i)));
                                                    let _e1129_ = (_e881_ * (bitcast<f32>(((_e1109_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1113_)) * _e1113_)) * _e1113_)) * _e1113_)) * _e1113_))));
                                                    let _e1130_ = bitcast<u32>(_e1129_);
                                                    let _e1131_ = (_e1130_ & 2139095040u);
                                                    let _e1132_ = (_e1131_ == 2139095040u);
                                                    if _e1132_ {
                                                        if ((_e1130_ & 2147483647u) > 2139095040u) {
                                                            phi_3571_ = 0.00001f;
                                                        } else {
                                                            if ((_e1130_ & 2147483648u) == 0u) {
                                                                phi_3570_ = 64f;
                                                            } else {
                                                                phi_3570_ = 0.00001f;
                                                            }
                                                            let _e1149_ = phi_3570_;
                                                            phi_3571_ = _e1149_;
                                                        }
                                                        let _e1151_ = phi_3571_;
                                                        phi_3630_ = _e1151_;
                                                    } else {
                                                        if (_e1129_ < 0.00001f) {
                                                            phi_3629_ = 0.00001f;
                                                        } else {
                                                            if (_e1129_ > 64f) {
                                                                phi_3628_ = 64f;
                                                            } else {
                                                                if _e1132_ {
                                                                    phi_3622_ = true;
                                                                } else {
                                                                    phi_3622_ = (_e1131_ == 0u);
                                                                }
                                                                let _e1137_ = phi_3622_;
                                                                phi_3628_ = bitcast<f32>(select(_e1130_, 0u, _e1137_));
                                                            }
                                                            let _e1141_ = phi_3628_;
                                                            phi_3629_ = _e1141_;
                                                        }
                                                        let _e1143_ = phi_3629_;
                                                        phi_3630_ = _e1143_;
                                                    }
                                                    let _e1153_ = phi_3630_;
                                                    let _e1157_ = (_e912_ + (_e1005_ * select(0f, _e1076_, (_e1076_ > 0f))));
                                                    let _e1158_ = bitcast<u32>(_e1157_);
                                                    let _e1159_ = (_e1158_ & 2139095040u);
                                                    let _e1160_ = (_e1159_ == 2139095040u);
                                                    if _e1160_ {
                                                        if ((_e1158_ & 2147483647u) > 2139095040u) {
                                                            phi_3707_ = 0f;
                                                        } else {
                                                            if ((_e1158_ & 2147483648u) == 0u) {
                                                                phi_3706_ = 64f;
                                                            } else {
                                                                phi_3706_ = 0f;
                                                            }
                                                            let _e1177_ = phi_3706_;
                                                            phi_3707_ = _e1177_;
                                                        }
                                                        let _e1179_ = phi_3707_;
                                                        phi_3766_ = _e1179_;
                                                    } else {
                                                        if (_e1157_ < 0f) {
                                                            phi_3765_ = 0f;
                                                        } else {
                                                            if (_e1157_ > 64f) {
                                                                phi_3764_ = 64f;
                                                            } else {
                                                                if _e1160_ {
                                                                    phi_3758_ = true;
                                                                } else {
                                                                    phi_3758_ = (_e1159_ == 0u);
                                                                }
                                                                let _e1165_ = phi_3758_;
                                                                phi_3764_ = bitcast<f32>(select(_e1158_, 0u, _e1165_));
                                                            }
                                                            let _e1169_ = phi_3764_;
                                                            phi_3765_ = _e1169_;
                                                        }
                                                        let _e1171_ = phi_3765_;
                                                        phi_3766_ = _e1171_;
                                                    }
                                                    let _e1181_ = phi_3766_;
                                                    let _e1184_ = (1f + (_e1153_ * (_e1153_ + _e1181_)));
                                                    let _e1187_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1184_)));
                                                    let _e1191_ = (_e1187_ + (_e1187_ * (1f - (_e1184_ * _e1187_))));
                                                    let _e1195_ = (_e1191_ + (_e1191_ * (1f - (_e1184_ * _e1191_))));
                                                    let _e1196_ = (_e1153_ * _e1195_);
                                                    let _e1197_ = (_e1153_ * _e1196_);
                                                    if _e288_ {
                                                        let _e1198_ = (_e1196_ + _e1196_);
                                                        let _e1199_ = (_e1197_ + _e1197_);
                                                        phi_3796_ = type_19_(((_e1195_ + _e1195_) - 1f), -(_e1198_), _e1198_, (1f - _e1199_), (_e1198_ * _e1014_), (_e1199_ * _e1014_));
                                                    } else {
                                                        phi_3796_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1208_ = phi_3796_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_3807_ = _e807_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3807_ = _e807_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3807_ = _e807_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3807_ = _e807_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1215_ = phi_3807_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_3818_ = _e814_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3818_ = _e814_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3818_ = _e814_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3818_ = _e814_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1222_ = phi_3818_;
                                                    let _e1224_ = (_e105_ & 255u);
                                                    let _e1226_ = (_e1224_ >> bitcast<u32>(1i));
                                                    let _e1228_ = ((_e1224_ & 1u) != 0u);
                                                    if _e1228_ {
                                                    } else {
                                                        let _e1229_ = (_e1226_ & 127u);
                                                        if (_e1229_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1229_] = _e1208_.member;
                                                        let _e1234_ = (128u + _e1229_);
                                                        if (_e1234_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1234_] = _e1208_.member_1_;
                                                        let _e1238_ = (256u + _e1229_);
                                                        if (_e1238_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1238_] = _e1208_.member_2_;
                                                        let _e1242_ = (384u + _e1229_);
                                                        if (_e1242_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1242_] = _e1208_.member_3_;
                                                        let _e1246_ = (512u + _e1229_);
                                                        if (_e1246_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1246_] = _e1208_.member_4_;
                                                        let _e1250_ = (640u + _e1229_);
                                                        if (_e1250_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1250_] = _e1208_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    if _e1228_ {
                                                        let _e1253_ = (_e1226_ & 127u);
                                                        if (_e1253_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1256_ = scan_scratch[_e1253_];
                                                        let _e1257_ = (128u + _e1253_);
                                                        if (_e1257_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1260_ = scan_scratch[_e1257_];
                                                        let _e1261_ = (256u + _e1253_);
                                                        if (_e1261_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1264_ = scan_scratch[_e1261_];
                                                        let _e1265_ = (384u + _e1253_);
                                                        if (_e1265_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1268_ = scan_scratch[_e1265_];
                                                        let _e1269_ = (512u + _e1253_);
                                                        if (_e1269_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1272_ = scan_scratch[_e1269_];
                                                        let _e1273_ = (640u + _e1253_);
                                                        if (_e1273_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1276_ = scan_scratch[_e1273_];
                                                        phi_3964_ = type_19_(((_e1208_.member * _e1256_) + (_e1208_.member_1_ * _e1264_)), ((_e1208_.member * _e1260_) + (_e1208_.member_1_ * _e1268_)), ((_e1208_.member_2_ * _e1256_) + (_e1208_.member_3_ * _e1264_)), ((_e1208_.member_2_ * _e1260_) + (_e1208_.member_3_ * _e1268_)), (((_e1208_.member * _e1272_) + (_e1208_.member_1_ * _e1276_)) + _e1208_.member_4_), (((_e1208_.member_2_ * _e1272_) + (_e1208_.member_3_ * _e1276_)) + _e1208_.member_5_));
                                                        phi_3965_ = type_19_(_e1256_, _e1260_, _e1264_, _e1268_, _e1272_, _e1276_);
                                                    } else {
                                                        phi_3964_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        phi_3965_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1306_ = phi_3964_;
                                                    let _e1308_ = phi_3965_;
                                                    workgroupBarrier();
                                                    if _e1228_ {
                                                        let _e1309_ = (_e1226_ & 127u);
                                                        if (_e1309_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1309_] = _e1306_.member;
                                                        let _e1314_ = (128u + _e1309_);
                                                        if (_e1314_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1314_] = _e1306_.member_1_;
                                                        let _e1318_ = (256u + _e1309_);
                                                        if (_e1318_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1318_] = _e1306_.member_2_;
                                                        let _e1322_ = (384u + _e1309_);
                                                        if (_e1322_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1322_] = _e1306_.member_3_;
                                                        let _e1326_ = (512u + _e1309_);
                                                        if (_e1326_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1326_] = _e1306_.member_4_;
                                                        let _e1330_ = (640u + _e1309_);
                                                        if (_e1330_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1330_] = _e1306_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    let _e1333_ = (_e1224_ < 128u);
                                                    if _e1333_ {
                                                        let _e1334_ = (_e1224_ & 127u);
                                                        if (_e1334_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1337_ = scan_scratch[_e1334_];
                                                        let _e1338_ = (128u + _e1334_);
                                                        if (_e1338_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1341_ = scan_scratch[_e1338_];
                                                        let _e1342_ = (256u + _e1334_);
                                                        if (_e1342_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1345_ = scan_scratch[_e1342_];
                                                        let _e1346_ = (384u + _e1334_);
                                                        if (_e1346_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1349_ = scan_scratch[_e1346_];
                                                        let _e1350_ = (512u + _e1334_);
                                                        if (_e1350_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1353_ = scan_scratch[_e1350_];
                                                        let _e1354_ = (640u + _e1334_);
                                                        if (_e1354_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1357_ = scan_scratch[_e1354_];
                                                        phi_4071_ = type_19_(_e1337_, _e1341_, _e1345_, _e1349_, _e1353_, _e1357_);
                                                    } else {
                                                        phi_4071_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1360_ = phi_4071_;
                                                    phi_4073_ = 1u;
                                                    phi_4076_ = _e1360_;
                                                    loop {
                                                        let _e1362_ = phi_4073_;
                                                        let _e1364_ = phi_4076_;
                                                        let _e1365_ = (_e1362_ < 128u);
                                                        if _e1365_ {
                                                            if _e1333_ {
                                                                let _e1366_ = (_e1224_ >= _e1362_);
                                                                if _e1366_ {
                                                                    let _e1368_ = ((_e1224_ - _e1362_) & 127u);
                                                                    if (_e1368_ < 1024u) {
                                                                    } else {
                                                                        phi_18714_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1371_ = scan_scratch[_e1368_];
                                                                    let _e1372_ = (128u + _e1368_);
                                                                    if (_e1372_ < 1024u) {
                                                                    } else {
                                                                        phi_18714_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1375_ = scan_scratch[_e1372_];
                                                                    let _e1376_ = (256u + _e1368_);
                                                                    if (_e1376_ < 1024u) {
                                                                    } else {
                                                                        phi_18714_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1379_ = scan_scratch[_e1376_];
                                                                    let _e1380_ = (384u + _e1368_);
                                                                    if (_e1380_ < 1024u) {
                                                                    } else {
                                                                        phi_18714_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1383_ = scan_scratch[_e1380_];
                                                                    let _e1384_ = (512u + _e1368_);
                                                                    if (_e1384_ < 1024u) {
                                                                    } else {
                                                                        phi_18714_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1387_ = scan_scratch[_e1384_];
                                                                    let _e1388_ = (640u + _e1368_);
                                                                    if (_e1388_ < 1024u) {
                                                                    } else {
                                                                        phi_18714_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1391_ = scan_scratch[_e1388_];
                                                                    phi_4176_ = type_19_(((_e1364_.member * _e1371_) + (_e1364_.member_1_ * _e1379_)), ((_e1364_.member * _e1375_) + (_e1364_.member_1_ * _e1383_)), ((_e1364_.member_2_ * _e1371_) + (_e1364_.member_3_ * _e1379_)), ((_e1364_.member_2_ * _e1375_) + (_e1364_.member_3_ * _e1383_)), (((_e1364_.member * _e1387_) + (_e1364_.member_1_ * _e1391_)) + _e1364_.member_4_), (((_e1364_.member_2_ * _e1387_) + (_e1364_.member_3_ * _e1391_)) + _e1364_.member_5_));
                                                                } else {
                                                                    phi_4176_ = type_19_();
                                                                }
                                                                let _e1420_ = phi_4176_;
                                                                phi_4178_ = _e1420_;
                                                                phi_4179_ = select(true, false, _e1366_);
                                                            } else {
                                                                phi_4178_ = type_19_();
                                                                phi_4179_ = true;
                                                            }
                                                            let _e1423_ = phi_4178_;
                                                            let _e1425_ = phi_4179_;
                                                            if _e1425_ {
                                                                phi_4183_ = _e1364_;
                                                            } else {
                                                                phi_4183_ = _e1423_;
                                                            }
                                                            let _e1427_ = phi_4183_;
                                                            workgroupBarrier();
                                                            if _e1333_ {
                                                                let _e1428_ = (_e1224_ & 127u);
                                                                if (_e1428_ < 1024u) {
                                                                } else {
                                                                    phi_18714_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1428_] = _e1427_.member;
                                                                let _e1433_ = (128u + _e1428_);
                                                                if (_e1433_ < 1024u) {
                                                                } else {
                                                                    phi_18714_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1433_] = _e1427_.member_1_;
                                                                let _e1437_ = (256u + _e1428_);
                                                                if (_e1437_ < 1024u) {
                                                                } else {
                                                                    phi_18714_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1437_] = _e1427_.member_2_;
                                                                let _e1441_ = (384u + _e1428_);
                                                                if (_e1441_ < 1024u) {
                                                                } else {
                                                                    phi_18714_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1441_] = _e1427_.member_3_;
                                                                let _e1445_ = (512u + _e1428_);
                                                                if (_e1445_ < 1024u) {
                                                                } else {
                                                                    phi_18714_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1445_] = _e1427_.member_4_;
                                                                let _e1449_ = (640u + _e1428_);
                                                                if (_e1449_ < 1024u) {
                                                                } else {
                                                                    phi_18714_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1449_] = _e1427_.member_5_;
                                                                phi_4236_ = _e1427_;
                                                            } else {
                                                                phi_4236_ = _e1364_;
                                                            }
                                                            let _e1453_ = phi_4236_;
                                                            workgroupBarrier();
                                                            phi_4074_ = (_e1362_ << bitcast<u32>(1i));
                                                            phi_4077_ = _e1453_;
                                                        } else {
                                                            phi_4074_ = u32();
                                                            phi_4077_ = type_19_();
                                                        }
                                                        let _e1457_ = phi_4074_;
                                                        let _e1459_ = phi_4077_;
                                                        phi_4073_ = _e1457_;
                                                        phi_4076_ = _e1459_;
                                                        phi_18714_ = _e830_;
                                                        if !(_e1365_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e1462_ = phi_18714_;
                                                    phi_19161_ = _e1462_;
                                                    if _e1462_ {
                                                        break;
                                                    }
                                                    let _e1463_ = (_e1226_ == 0u);
                                                    if _e1463_ {
                                                        phi_4300_ = array<f32, 2>(_e1215_, _e1222_);
                                                    } else {
                                                        let _e1465_ = ((_e1226_ - 1u) & 127u);
                                                        if (_e1465_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1468_ = scan_scratch[_e1465_];
                                                        let _e1469_ = (128u + _e1465_);
                                                        if (_e1469_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1472_ = scan_scratch[_e1469_];
                                                        let _e1473_ = (256u + _e1465_);
                                                        if (_e1473_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1476_ = scan_scratch[_e1473_];
                                                        let _e1477_ = (384u + _e1465_);
                                                        if (_e1477_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1480_ = scan_scratch[_e1477_];
                                                        let _e1481_ = (512u + _e1465_);
                                                        if (_e1481_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1484_ = scan_scratch[_e1481_];
                                                        let _e1485_ = (640u + _e1465_);
                                                        if (_e1485_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e1488_ = scan_scratch[_e1485_];
                                                        phi_4300_ = array<f32, 2>((((_e1468_ * _e1215_) + (_e1472_ * _e1222_)) + _e1484_), (((_e1476_ * _e1215_) + (_e1480_ * _e1222_)) + _e1488_));
                                                    }
                                                    let _e1499_ = phi_4300_;
                                                    if _e1228_ {
                                                        phi_4323_ = array<f32, 2>((((_e1308_.member * _e1499_[0]) + (_e1308_.member_1_ * _e1499_[1])) + _e1308_.member_4_), (((_e1308_.member_2_ * _e1499_[0]) + (_e1308_.member_3_ * _e1499_[1])) + _e1308_.member_5_));
                                                    } else {
                                                        phi_4323_ = _e1499_;
                                                    }
                                                    let _e1518_ = phi_4323_;
                                                    workgroupBarrier();
                                                    let _e1519_ = (_e294_ == 0u);
                                                    if _e1519_ {
                                                        phi_4334_ = 0u;
                                                    } else {
                                                        if (_e294_ <= 256u) {
                                                            phi_4333_ = (_e294_ - 1u);
                                                        } else {
                                                            phi_4333_ = 255u;
                                                        }
                                                        let _e1523_ = phi_4333_;
                                                        phi_4334_ = _e1523_;
                                                    }
                                                    let _e1525_ = phi_4334_;
                                                    if _e1519_ {
                                                        if (_e1224_ == 0u) {
                                                            scan_scratch[0] = _e1215_;
                                                            scan_scratch[1] = _e1222_;
                                                        }
                                                    } else {
                                                        if (_e1224_ == _e1525_) {
                                                            let _e1543_ = bitcast<u32>((((_e1208_.member * _e1518_[0]) + (_e1208_.member_1_ * _e1518_[1])) + _e1208_.member_4_));
                                                            let _e1544_ = (_e1543_ & 2139095040u);
                                                            if (_e1544_ == 2139095040u) {
                                                                phi_4377_ = true;
                                                            } else {
                                                                phi_4377_ = (_e1544_ == 0u);
                                                            }
                                                            let _e1548_ = phi_4377_;
                                                            scan_scratch[0] = bitcast<f32>(select(_e1543_, 0u, _e1548_));
                                                            let _e1552_ = bitcast<u32>((((_e1208_.member_2_ * _e1518_[0]) + (_e1208_.member_3_ * _e1518_[1])) + _e1208_.member_5_));
                                                            let _e1553_ = (_e1552_ & 2139095040u);
                                                            if (_e1553_ == 2139095040u) {
                                                                phi_4394_ = true;
                                                            } else {
                                                                phi_4394_ = (_e1553_ == 0u);
                                                            }
                                                            let _e1557_ = phi_4394_;
                                                            scan_scratch[1] = bitcast<f32>(select(_e1552_, 0u, _e1557_));
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_4416_ = vec4<f32>(_e1518_[0], _e846_.y, _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4416_ = vec4<f32>(_e846_.x, _e1518_[0], _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4416_ = vec4<f32>(_e846_.x, _e846_.y, _e1518_[0], _e846_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4416_ = vec4<f32>(_e846_.x, _e846_.y, _e846_.z, _e1518_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1587_ = phi_4416_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_4428_ = vec4<f32>(_e1518_[1], _e844_.y, _e844_.z, _e844_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4428_ = vec4<f32>(_e844_.x, _e1518_[1], _e844_.z, _e844_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4428_ = vec4<f32>(_e844_.x, _e844_.y, _e1518_[1], _e844_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4428_ = vec4<f32>(_e844_.x, _e844_.y, _e844_.z, _e1518_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1611_ = phi_4428_;
                                                    if _e288_ {
                                                        let _e1612_ = (_e1014_ - _e1518_[1]);
                                                        let _e1616_ = bitcast<u32>(((_e1195_ * _e1518_[0]) + (_e1196_ * _e1612_)));
                                                        let _e1617_ = (_e1616_ & 2139095040u);
                                                        if (_e1617_ == 2139095040u) {
                                                            phi_4448_ = true;
                                                        } else {
                                                            phi_4448_ = (_e1617_ == 0u);
                                                        }
                                                        let _e1621_ = phi_4448_;
                                                        let _e1623_ = bitcast<f32>(select(_e1616_, 0u, _e1621_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_4464_ = vec4<f32>(_e1623_, _e836_.y, _e836_.z, _e836_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4464_ = vec4<f32>(_e836_.x, _e1623_, _e836_.z, _e836_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4464_ = vec4<f32>(_e836_.x, _e836_.y, _e1623_, _e836_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4464_ = vec4<f32>(_e836_.x, _e836_.y, _e836_.z, _e1623_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1646_ = phi_4464_;
                                                        let _e1651_ = bitcast<u32>(((_e1518_[1] + (_e1196_ * _e1518_[0])) + (_e1197_ * _e1612_)));
                                                        let _e1652_ = (_e1651_ & 2139095040u);
                                                        if (_e1652_ == 2139095040u) {
                                                            phi_4481_ = true;
                                                        } else {
                                                            phi_4481_ = (_e1652_ == 0u);
                                                        }
                                                        let _e1656_ = phi_4481_;
                                                        let _e1658_ = bitcast<f32>(select(_e1651_, 0u, _e1656_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_4497_ = vec4<f32>(_e1658_, _e838_.y, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4497_ = vec4<f32>(_e838_.x, _e1658_, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4497_ = vec4<f32>(_e838_.x, _e838_.y, _e1658_, _e838_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4497_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e1658_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1681_ = phi_4497_;
                                                        phi_4498_ = _e1646_;
                                                        phi_4499_ = _e1681_;
                                                    } else {
                                                        phi_4498_ = _e836_;
                                                        phi_4499_ = _e838_;
                                                    }
                                                    let _e1683_ = phi_4498_;
                                                    let _e1685_ = phi_4499_;
                                                    if _e131_ {
                                                        phi_19130_ = _e1462_;
                                                        phi_5813_ = _e832_;
                                                        phi_5814_ = _e834_;
                                                        phi_5815_ = _e840_;
                                                        phi_5816_ = _e842_;
                                                    } else {
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_4513_ = _e796_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4513_ = _e796_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4513_ = _e796_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4513_ = _e796_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1692_ = phi_4513_;
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_4524_ = _e794_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4524_ = _e794_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4524_ = _e794_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4524_ = _e794_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1699_ = phi_4524_;
                                                        let _e1700_ = bitcast<u32>(_e1692_);
                                                        let _e1701_ = (_e1700_ & 2139095040u);
                                                        let _e1702_ = (_e1701_ == 2139095040u);
                                                        if _e1702_ {
                                                            if ((_e1700_ & 2147483647u) > 2139095040u) {
                                                                phi_4591_ = 0f;
                                                            } else {
                                                                if ((_e1700_ & 2147483648u) == 0u) {
                                                                    phi_4590_ = 64f;
                                                                } else {
                                                                    phi_4590_ = -64f;
                                                                }
                                                                let _e1719_ = phi_4590_;
                                                                phi_4591_ = _e1719_;
                                                            }
                                                            let _e1721_ = phi_4591_;
                                                            phi_4650_ = _e1721_;
                                                        } else {
                                                            if (_e1692_ < -64f) {
                                                                phi_4649_ = -64f;
                                                            } else {
                                                                if (_e1692_ > 64f) {
                                                                    phi_4648_ = 64f;
                                                                } else {
                                                                    if _e1702_ {
                                                                        phi_4642_ = true;
                                                                    } else {
                                                                        phi_4642_ = (_e1701_ == 0u);
                                                                    }
                                                                    let _e1707_ = phi_4642_;
                                                                    phi_4648_ = bitcast<f32>(select(_e1700_, 0u, _e1707_));
                                                                }
                                                                let _e1711_ = phi_4648_;
                                                                phi_4649_ = _e1711_;
                                                            }
                                                            let _e1713_ = phi_4649_;
                                                            phi_4650_ = _e1713_;
                                                        }
                                                        let _e1723_ = phi_4650_;
                                                        let _e1724_ = bitcast<u32>(_e1699_);
                                                        let _e1725_ = (_e1724_ & 2139095040u);
                                                        let _e1726_ = (_e1725_ == 2139095040u);
                                                        if _e1726_ {
                                                            if ((_e1724_ & 2147483647u) > 2139095040u) {
                                                                phi_4717_ = 0f;
                                                            } else {
                                                                if ((_e1724_ & 2147483648u) == 0u) {
                                                                    phi_4716_ = 64f;
                                                                } else {
                                                                    phi_4716_ = -64f;
                                                                }
                                                                let _e1743_ = phi_4716_;
                                                                phi_4717_ = _e1743_;
                                                            }
                                                            let _e1745_ = phi_4717_;
                                                            phi_4776_ = _e1745_;
                                                        } else {
                                                            if (_e1699_ < -64f) {
                                                                phi_4775_ = -64f;
                                                            } else {
                                                                if (_e1699_ > 64f) {
                                                                    phi_4774_ = 64f;
                                                                } else {
                                                                    if _e1726_ {
                                                                        phi_4768_ = true;
                                                                    } else {
                                                                        phi_4768_ = (_e1725_ == 0u);
                                                                    }
                                                                    let _e1731_ = phi_4768_;
                                                                    phi_4774_ = bitcast<f32>(select(_e1724_, 0u, _e1731_));
                                                                }
                                                                let _e1735_ = phi_4774_;
                                                                phi_4775_ = _e1735_;
                                                            }
                                                            let _e1737_ = phi_4775_;
                                                            phi_4776_ = _e1737_;
                                                        }
                                                        let _e1747_ = phi_4776_;
                                                        let _e1750_ = ((_e943_ * _e1723_) + (_e974_ * _e1747_));
                                                        let _e1752_ = select(-5f, _e1750_, (_e1750_ >= -5f));
                                                        let _e1754_ = select(5f, _e1752_, (_e1752_ <= 5f));
                                                        let _e1756_ = bitcast<u32>((_e1754_ + 12582912f));
                                                        let _e1760_ = (_e1754_ - f32((bitcast<i32>(_e1756_) - 1262485504i)));
                                                        let _e1776_ = (_e881_ * (bitcast<f32>(((_e1756_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1760_)) * _e1760_)) * _e1760_)) * _e1760_)) * _e1760_))));
                                                        let _e1777_ = bitcast<u32>(_e1776_);
                                                        let _e1778_ = (_e1777_ & 2139095040u);
                                                        let _e1779_ = (_e1778_ == 2139095040u);
                                                        if _e1779_ {
                                                            if ((_e1777_ & 2147483647u) > 2139095040u) {
                                                                phi_4884_ = 0.00001f;
                                                            } else {
                                                                if ((_e1777_ & 2147483648u) == 0u) {
                                                                    phi_4883_ = 64f;
                                                                } else {
                                                                    phi_4883_ = 0.00001f;
                                                                }
                                                                let _e1796_ = phi_4883_;
                                                                phi_4884_ = _e1796_;
                                                            }
                                                            let _e1798_ = phi_4884_;
                                                            phi_4943_ = _e1798_;
                                                        } else {
                                                            if (_e1776_ < 0.00001f) {
                                                                phi_4942_ = 0.00001f;
                                                            } else {
                                                                if (_e1776_ > 64f) {
                                                                    phi_4941_ = 64f;
                                                                } else {
                                                                    if _e1779_ {
                                                                        phi_4935_ = true;
                                                                    } else {
                                                                        phi_4935_ = (_e1778_ == 0u);
                                                                    }
                                                                    let _e1784_ = phi_4935_;
                                                                    phi_4941_ = bitcast<f32>(select(_e1777_, 0u, _e1784_));
                                                                }
                                                                let _e1788_ = phi_4941_;
                                                                phi_4942_ = _e1788_;
                                                            }
                                                            let _e1790_ = phi_4942_;
                                                            phi_4943_ = _e1790_;
                                                        }
                                                        let _e1800_ = phi_4943_;
                                                        let _e1804_ = (_e912_ + (_e1005_ * select(0f, _e1723_, (_e1723_ > 0f))));
                                                        let _e1805_ = bitcast<u32>(_e1804_);
                                                        let _e1806_ = (_e1805_ & 2139095040u);
                                                        let _e1807_ = (_e1806_ == 2139095040u);
                                                        if _e1807_ {
                                                            if ((_e1805_ & 2147483647u) > 2139095040u) {
                                                                phi_5020_ = 0f;
                                                            } else {
                                                                if ((_e1805_ & 2147483648u) == 0u) {
                                                                    phi_5019_ = 64f;
                                                                } else {
                                                                    phi_5019_ = 0f;
                                                                }
                                                                let _e1824_ = phi_5019_;
                                                                phi_5020_ = _e1824_;
                                                            }
                                                            let _e1826_ = phi_5020_;
                                                            phi_5079_ = _e1826_;
                                                        } else {
                                                            if (_e1804_ < 0f) {
                                                                phi_5078_ = 0f;
                                                            } else {
                                                                if (_e1804_ > 64f) {
                                                                    phi_5077_ = 64f;
                                                                } else {
                                                                    if _e1807_ {
                                                                        phi_5071_ = true;
                                                                    } else {
                                                                        phi_5071_ = (_e1806_ == 0u);
                                                                    }
                                                                    let _e1812_ = phi_5071_;
                                                                    phi_5077_ = bitcast<f32>(select(_e1805_, 0u, _e1812_));
                                                                }
                                                                let _e1816_ = phi_5077_;
                                                                phi_5078_ = _e1816_;
                                                            }
                                                            let _e1818_ = phi_5078_;
                                                            phi_5079_ = _e1818_;
                                                        }
                                                        let _e1828_ = phi_5079_;
                                                        let _e1831_ = (1f + (_e1800_ * (_e1800_ + _e1828_)));
                                                        let _e1834_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1831_)));
                                                        let _e1838_ = (_e1834_ + (_e1834_ * (1f - (_e1831_ * _e1834_))));
                                                        let _e1842_ = (_e1838_ + (_e1838_ * (1f - (_e1831_ * _e1838_))));
                                                        let _e1843_ = (_e1800_ * _e1842_);
                                                        let _e1844_ = (_e1800_ * _e1843_);
                                                        if _e288_ {
                                                            let _e1845_ = (_e1843_ + _e1843_);
                                                            let _e1846_ = (_e1844_ + _e1844_);
                                                            phi_5109_ = type_19_(((_e1842_ + _e1842_) - 1f), -(_e1845_), _e1845_, (1f - _e1846_), (_e1845_ * _e1027_), (_e1846_ * _e1027_));
                                                        } else {
                                                            phi_5109_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1855_ = phi_5109_;
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_5120_ = _e821_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5120_ = _e821_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5120_ = _e821_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5120_ = _e821_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1862_ = phi_5120_;
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_5131_ = _e828_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5131_ = _e828_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5131_ = _e828_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5131_ = _e828_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1869_ = phi_5131_;
                                                        if _e1228_ {
                                                        } else {
                                                            let _e1871_ = (_e1226_ & 127u);
                                                            if (_e1871_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1871_] = _e1855_.member;
                                                            let _e1876_ = (128u + _e1871_);
                                                            if (_e1876_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1876_] = _e1855_.member_1_;
                                                            let _e1880_ = (256u + _e1871_);
                                                            if (_e1880_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1880_] = _e1855_.member_2_;
                                                            let _e1884_ = (384u + _e1871_);
                                                            if (_e1884_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1884_] = _e1855_.member_3_;
                                                            let _e1888_ = (512u + _e1871_);
                                                            if (_e1888_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1888_] = _e1855_.member_4_;
                                                            let _e1892_ = (640u + _e1871_);
                                                            if (_e1892_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1892_] = _e1855_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1228_ {
                                                            let _e1895_ = (_e1226_ & 127u);
                                                            if (_e1895_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1898_ = scan_scratch[_e1895_];
                                                            let _e1899_ = (128u + _e1895_);
                                                            if (_e1899_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1902_ = scan_scratch[_e1899_];
                                                            let _e1903_ = (256u + _e1895_);
                                                            if (_e1903_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1906_ = scan_scratch[_e1903_];
                                                            let _e1907_ = (384u + _e1895_);
                                                            if (_e1907_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1910_ = scan_scratch[_e1907_];
                                                            let _e1911_ = (512u + _e1895_);
                                                            if (_e1911_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1914_ = scan_scratch[_e1911_];
                                                            let _e1915_ = (640u + _e1895_);
                                                            if (_e1915_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1918_ = scan_scratch[_e1915_];
                                                            phi_5277_ = type_19_(((_e1855_.member * _e1898_) + (_e1855_.member_1_ * _e1906_)), ((_e1855_.member * _e1902_) + (_e1855_.member_1_ * _e1910_)), ((_e1855_.member_2_ * _e1898_) + (_e1855_.member_3_ * _e1906_)), ((_e1855_.member_2_ * _e1902_) + (_e1855_.member_3_ * _e1910_)), (((_e1855_.member * _e1914_) + (_e1855_.member_1_ * _e1918_)) + _e1855_.member_4_), (((_e1855_.member_2_ * _e1914_) + (_e1855_.member_3_ * _e1918_)) + _e1855_.member_5_));
                                                            phi_5278_ = type_19_(_e1898_, _e1902_, _e1906_, _e1910_, _e1914_, _e1918_);
                                                        } else {
                                                            phi_5277_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_5278_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1948_ = phi_5277_;
                                                        let _e1950_ = phi_5278_;
                                                        workgroupBarrier();
                                                        if _e1228_ {
                                                            let _e1951_ = (_e1226_ & 127u);
                                                            if (_e1951_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1951_] = _e1948_.member;
                                                            let _e1956_ = (128u + _e1951_);
                                                            if (_e1956_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1956_] = _e1948_.member_1_;
                                                            let _e1960_ = (256u + _e1951_);
                                                            if (_e1960_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1960_] = _e1948_.member_2_;
                                                            let _e1964_ = (384u + _e1951_);
                                                            if (_e1964_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1964_] = _e1948_.member_3_;
                                                            let _e1968_ = (512u + _e1951_);
                                                            if (_e1968_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1968_] = _e1948_.member_4_;
                                                            let _e1972_ = (640u + _e1951_);
                                                            if (_e1972_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1972_] = _e1948_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1333_ {
                                                            let _e1975_ = (_e1224_ & 127u);
                                                            if (_e1975_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1978_ = scan_scratch[_e1975_];
                                                            let _e1979_ = (128u + _e1975_);
                                                            if (_e1979_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1982_ = scan_scratch[_e1979_];
                                                            let _e1983_ = (256u + _e1975_);
                                                            if (_e1983_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1986_ = scan_scratch[_e1983_];
                                                            let _e1987_ = (384u + _e1975_);
                                                            if (_e1987_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1990_ = scan_scratch[_e1987_];
                                                            let _e1991_ = (512u + _e1975_);
                                                            if (_e1991_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1994_ = scan_scratch[_e1991_];
                                                            let _e1995_ = (640u + _e1975_);
                                                            if (_e1995_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e1998_ = scan_scratch[_e1995_];
                                                            phi_5384_ = type_19_(_e1978_, _e1982_, _e1986_, _e1990_, _e1994_, _e1998_);
                                                        } else {
                                                            phi_5384_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e2001_ = phi_5384_;
                                                        phi_5386_ = 1u;
                                                        phi_5389_ = _e2001_;
                                                        loop {
                                                            let _e2003_ = phi_5386_;
                                                            let _e2005_ = phi_5389_;
                                                            let _e2006_ = (_e2003_ < 128u);
                                                            if _e2006_ {
                                                                if _e1333_ {
                                                                    let _e2007_ = (_e1224_ >= _e2003_);
                                                                    if _e2007_ {
                                                                        let _e2009_ = ((_e1224_ - _e2003_) & 127u);
                                                                        if (_e2009_ < 1024u) {
                                                                        } else {
                                                                            phi_19007_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2012_ = scan_scratch[_e2009_];
                                                                        let _e2013_ = (128u + _e2009_);
                                                                        if (_e2013_ < 1024u) {
                                                                        } else {
                                                                            phi_19007_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2016_ = scan_scratch[_e2013_];
                                                                        let _e2017_ = (256u + _e2009_);
                                                                        if (_e2017_ < 1024u) {
                                                                        } else {
                                                                            phi_19007_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2020_ = scan_scratch[_e2017_];
                                                                        let _e2021_ = (384u + _e2009_);
                                                                        if (_e2021_ < 1024u) {
                                                                        } else {
                                                                            phi_19007_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2024_ = scan_scratch[_e2021_];
                                                                        let _e2025_ = (512u + _e2009_);
                                                                        if (_e2025_ < 1024u) {
                                                                        } else {
                                                                            phi_19007_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2028_ = scan_scratch[_e2025_];
                                                                        let _e2029_ = (640u + _e2009_);
                                                                        if (_e2029_ < 1024u) {
                                                                        } else {
                                                                            phi_19007_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2032_ = scan_scratch[_e2029_];
                                                                        phi_5489_ = type_19_(((_e2005_.member * _e2012_) + (_e2005_.member_1_ * _e2020_)), ((_e2005_.member * _e2016_) + (_e2005_.member_1_ * _e2024_)), ((_e2005_.member_2_ * _e2012_) + (_e2005_.member_3_ * _e2020_)), ((_e2005_.member_2_ * _e2016_) + (_e2005_.member_3_ * _e2024_)), (((_e2005_.member * _e2028_) + (_e2005_.member_1_ * _e2032_)) + _e2005_.member_4_), (((_e2005_.member_2_ * _e2028_) + (_e2005_.member_3_ * _e2032_)) + _e2005_.member_5_));
                                                                    } else {
                                                                        phi_5489_ = type_19_();
                                                                    }
                                                                    let _e2061_ = phi_5489_;
                                                                    phi_5491_ = _e2061_;
                                                                    phi_5492_ = select(true, false, _e2007_);
                                                                } else {
                                                                    phi_5491_ = type_19_();
                                                                    phi_5492_ = true;
                                                                }
                                                                let _e2064_ = phi_5491_;
                                                                let _e2066_ = phi_5492_;
                                                                if _e2066_ {
                                                                    phi_5496_ = _e2005_;
                                                                } else {
                                                                    phi_5496_ = _e2064_;
                                                                }
                                                                let _e2068_ = phi_5496_;
                                                                workgroupBarrier();
                                                                if _e1333_ {
                                                                    let _e2069_ = (_e1224_ & 127u);
                                                                    if (_e2069_ < 1024u) {
                                                                    } else {
                                                                        phi_19007_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2069_] = _e2068_.member;
                                                                    let _e2074_ = (128u + _e2069_);
                                                                    if (_e2074_ < 1024u) {
                                                                    } else {
                                                                        phi_19007_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2074_] = _e2068_.member_1_;
                                                                    let _e2078_ = (256u + _e2069_);
                                                                    if (_e2078_ < 1024u) {
                                                                    } else {
                                                                        phi_19007_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2078_] = _e2068_.member_2_;
                                                                    let _e2082_ = (384u + _e2069_);
                                                                    if (_e2082_ < 1024u) {
                                                                    } else {
                                                                        phi_19007_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2082_] = _e2068_.member_3_;
                                                                    let _e2086_ = (512u + _e2069_);
                                                                    if (_e2086_ < 1024u) {
                                                                    } else {
                                                                        phi_19007_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2086_] = _e2068_.member_4_;
                                                                    let _e2090_ = (640u + _e2069_);
                                                                    if (_e2090_ < 1024u) {
                                                                    } else {
                                                                        phi_19007_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2090_] = _e2068_.member_5_;
                                                                    phi_5549_ = _e2068_;
                                                                } else {
                                                                    phi_5549_ = _e2005_;
                                                                }
                                                                let _e2094_ = phi_5549_;
                                                                workgroupBarrier();
                                                                phi_5387_ = (_e2003_ << bitcast<u32>(1i));
                                                                phi_5390_ = _e2094_;
                                                            } else {
                                                                phi_5387_ = u32();
                                                                phi_5390_ = type_19_();
                                                            }
                                                            let _e2098_ = phi_5387_;
                                                            let _e2100_ = phi_5390_;
                                                            phi_5386_ = _e2098_;
                                                            phi_5389_ = _e2100_;
                                                            phi_19007_ = _e1462_;
                                                            if !(_e2006_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e2103_ = phi_19007_;
                                                        phi_19161_ = _e2103_;
                                                        if _e2103_ {
                                                            break;
                                                        }
                                                        if _e1463_ {
                                                            phi_5613_ = array<f32, 2>(_e1862_, _e1869_);
                                                        } else {
                                                            let _e2105_ = ((_e1226_ - 1u) & 127u);
                                                            if (_e2105_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e2108_ = scan_scratch[_e2105_];
                                                            let _e2109_ = (128u + _e2105_);
                                                            if (_e2109_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e2112_ = scan_scratch[_e2109_];
                                                            let _e2113_ = (256u + _e2105_);
                                                            if (_e2113_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e2116_ = scan_scratch[_e2113_];
                                                            let _e2117_ = (384u + _e2105_);
                                                            if (_e2117_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e2120_ = scan_scratch[_e2117_];
                                                            let _e2121_ = (512u + _e2105_);
                                                            if (_e2121_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e2124_ = scan_scratch[_e2121_];
                                                            let _e2125_ = (640u + _e2105_);
                                                            if (_e2125_ < 1024u) {
                                                            } else {
                                                                phi_19161_ = true;
                                                                break;
                                                            }
                                                            let _e2128_ = scan_scratch[_e2125_];
                                                            phi_5613_ = array<f32, 2>((((_e2108_ * _e1862_) + (_e2112_ * _e1869_)) + _e2124_), (((_e2116_ * _e1862_) + (_e2120_ * _e1869_)) + _e2128_));
                                                        }
                                                        let _e2139_ = phi_5613_;
                                                        if _e1228_ {
                                                            phi_5636_ = array<f32, 2>((((_e1950_.member * _e2139_[0]) + (_e1950_.member_1_ * _e2139_[1])) + _e1950_.member_4_), (((_e1950_.member_2_ * _e2139_[0]) + (_e1950_.member_3_ * _e2139_[1])) + _e1950_.member_5_));
                                                        } else {
                                                            phi_5636_ = _e2139_;
                                                        }
                                                        let _e2158_ = phi_5636_;
                                                        workgroupBarrier();
                                                        if _e1519_ {
                                                            phi_5647_ = 0u;
                                                        } else {
                                                            if (_e294_ <= 256u) {
                                                                phi_5646_ = (_e294_ - 1u);
                                                            } else {
                                                                phi_5646_ = 255u;
                                                            }
                                                            let _e2162_ = phi_5646_;
                                                            phi_5647_ = _e2162_;
                                                        }
                                                        let _e2164_ = phi_5647_;
                                                        if _e1519_ {
                                                            if (_e1224_ == 0u) {
                                                                scan_scratch[0] = _e1862_;
                                                                scan_scratch[1] = _e1869_;
                                                            }
                                                        } else {
                                                            if (_e1224_ == _e2164_) {
                                                                let _e2182_ = bitcast<u32>((((_e1855_.member * _e2158_[0]) + (_e1855_.member_1_ * _e2158_[1])) + _e1855_.member_4_));
                                                                let _e2183_ = (_e2182_ & 2139095040u);
                                                                if (_e2183_ == 2139095040u) {
                                                                    phi_5690_ = true;
                                                                } else {
                                                                    phi_5690_ = (_e2183_ == 0u);
                                                                }
                                                                let _e2187_ = phi_5690_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e2182_, 0u, _e2187_));
                                                                let _e2191_ = bitcast<u32>((((_e1855_.member_2_ * _e2158_[0]) + (_e1855_.member_3_ * _e2158_[1])) + _e1855_.member_5_));
                                                                let _e2192_ = (_e2191_ & 2139095040u);
                                                                if (_e2192_ == 2139095040u) {
                                                                    phi_5707_ = true;
                                                                } else {
                                                                    phi_5707_ = (_e2192_ == 0u);
                                                                }
                                                                let _e2196_ = phi_5707_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e2191_, 0u, _e2196_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_5729_ = vec4<f32>(_e2158_[0], _e842_.y, _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5729_ = vec4<f32>(_e842_.x, _e2158_[0], _e842_.z, _e842_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5729_ = vec4<f32>(_e842_.x, _e842_.y, _e2158_[0], _e842_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5729_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e2158_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2226_ = phi_5729_;
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_5741_ = vec4<f32>(_e2158_[1], _e840_.y, _e840_.z, _e840_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5741_ = vec4<f32>(_e840_.x, _e2158_[1], _e840_.z, _e840_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5741_ = vec4<f32>(_e840_.x, _e840_.y, _e2158_[1], _e840_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5741_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e2158_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2250_ = phi_5741_;
                                                        if _e288_ {
                                                            let _e2251_ = (_e1027_ - _e2158_[1]);
                                                            let _e2255_ = bitcast<u32>(((_e1842_ * _e2158_[0]) + (_e1843_ * _e2251_)));
                                                            let _e2256_ = (_e2255_ & 2139095040u);
                                                            if (_e2256_ == 2139095040u) {
                                                                phi_5761_ = true;
                                                            } else {
                                                                phi_5761_ = (_e2256_ == 0u);
                                                            }
                                                            let _e2260_ = phi_5761_;
                                                            let _e2262_ = bitcast<f32>(select(_e2255_, 0u, _e2260_));
                                                            switch bitcast<i32>(_e850_) {
                                                                case 0: {
                                                                    phi_5777_ = vec4<f32>(_e2262_, _e832_.y, _e832_.z, _e832_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5777_ = vec4<f32>(_e832_.x, _e2262_, _e832_.z, _e832_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5777_ = vec4<f32>(_e832_.x, _e832_.y, _e2262_, _e832_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5777_ = vec4<f32>(_e832_.x, _e832_.y, _e832_.z, _e2262_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2285_ = phi_5777_;
                                                            let _e2290_ = bitcast<u32>(((_e2158_[1] + (_e1843_ * _e2158_[0])) + (_e1844_ * _e2251_)));
                                                            let _e2291_ = (_e2290_ & 2139095040u);
                                                            if (_e2291_ == 2139095040u) {
                                                                phi_5794_ = true;
                                                            } else {
                                                                phi_5794_ = (_e2291_ == 0u);
                                                            }
                                                            let _e2295_ = phi_5794_;
                                                            let _e2297_ = bitcast<f32>(select(_e2290_, 0u, _e2295_));
                                                            switch bitcast<i32>(_e850_) {
                                                                case 0: {
                                                                    phi_5810_ = vec4<f32>(_e2297_, _e834_.y, _e834_.z, _e834_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5810_ = vec4<f32>(_e834_.x, _e2297_, _e834_.z, _e834_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5810_ = vec4<f32>(_e834_.x, _e834_.y, _e2297_, _e834_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5810_ = vec4<f32>(_e834_.x, _e834_.y, _e834_.z, _e2297_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2320_ = phi_5810_;
                                                            phi_5811_ = _e2285_;
                                                            phi_5812_ = _e2320_;
                                                        } else {
                                                            phi_5811_ = _e832_;
                                                            phi_5812_ = _e834_;
                                                        }
                                                        let _e2322_ = phi_5811_;
                                                        let _e2324_ = phi_5812_;
                                                        phi_19130_ = _e2103_;
                                                        phi_5813_ = _e2322_;
                                                        phi_5814_ = _e2324_;
                                                        phi_5815_ = _e2250_;
                                                        phi_5816_ = _e2226_;
                                                    }
                                                    let _e2326_ = phi_19130_;
                                                    let _e2328_ = phi_5813_;
                                                    let _e2330_ = phi_5814_;
                                                    let _e2332_ = phi_5815_;
                                                    let _e2334_ = phi_5816_;
                                                    phi_19129_ = _e2326_;
                                                    phi_5817_ = _e2328_;
                                                    phi_5818_ = _e2330_;
                                                    phi_5819_ = _e1683_;
                                                    phi_5820_ = _e1685_;
                                                    phi_5821_ = _e2332_;
                                                    phi_5822_ = _e2334_;
                                                    phi_5823_ = _e1611_;
                                                    phi_5824_ = _e1587_;
                                                }
                                                let _e2336_ = phi_19129_;
                                                let _e2338_ = phi_5817_;
                                                let _e2340_ = phi_5818_;
                                                let _e2342_ = phi_5819_;
                                                let _e2344_ = phi_5820_;
                                                let _e2346_ = phi_5821_;
                                                let _e2348_ = phi_5822_;
                                                let _e2350_ = phi_5823_;
                                                let _e2352_ = phi_5824_;
                                                phi_19128_ = _e2336_;
                                                phi_5825_ = _e2338_;
                                                phi_5826_ = _e2340_;
                                                phi_5827_ = _e2342_;
                                                phi_5828_ = _e2344_;
                                                phi_5829_ = _e2346_;
                                                phi_5830_ = _e2348_;
                                                phi_5831_ = _e2350_;
                                                phi_5832_ = _e2352_;
                                                phi_5833_ = _e1038_;
                                            } else {
                                                phi_19128_ = _e830_;
                                                phi_5825_ = vec4<f32>();
                                                phi_5826_ = vec4<f32>();
                                                phi_5827_ = vec4<f32>();
                                                phi_5828_ = vec4<f32>();
                                                phi_5829_ = vec4<f32>();
                                                phi_5830_ = vec4<f32>();
                                                phi_5831_ = vec4<f32>();
                                                phi_5832_ = vec4<f32>();
                                                phi_5833_ = true;
                                            }
                                            let _e2354_ = phi_19128_;
                                            let _e2356_ = phi_5825_;
                                            let _e2358_ = phi_5826_;
                                            let _e2360_ = phi_5827_;
                                            let _e2362_ = phi_5828_;
                                            let _e2364_ = phi_5829_;
                                            let _e2366_ = phi_5830_;
                                            let _e2368_ = phi_5831_;
                                            let _e2370_ = phi_5832_;
                                            let _e2372_ = phi_5833_;
                                            if _e2372_ {
                                                let _e2375_ = (1f + (_e881_ * (_e881_ + _e912_)));
                                                let _e2378_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2375_)));
                                                let _e2382_ = (_e2378_ + (_e2378_ * (1f - (_e2375_ * _e2378_))));
                                                let _e2386_ = (_e2382_ + (_e2382_ * (1f - (_e2375_ * _e2382_))));
                                                let _e2387_ = (_e881_ * _e2386_);
                                                let _e2388_ = (_e881_ * _e2387_);
                                                if _e131_ {
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_5866_ = _e807_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_5866_ = _e807_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_5866_ = _e807_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_5866_ = _e807_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2861_ = phi_5866_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_5877_ = _e814_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_5877_ = _e814_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_5877_ = _e814_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_5877_ = _e814_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2868_ = phi_5877_;
                                                    let _e2870_ = (_e105_ & 255u);
                                                    let _e2871_ = (_e2387_ + _e2387_);
                                                    let _e2872_ = (_e2388_ + _e2388_);
                                                    let _e2874_ = ((_e2386_ + _e2386_) - 1f);
                                                    let _e2875_ = -(_e2871_);
                                                    let _e2876_ = (1f - _e2872_);
                                                    if _e288_ {
                                                        phi_5890_ = (_e2871_ * _e1014_);
                                                    } else {
                                                        phi_5890_ = 0f;
                                                    }
                                                    let _e2879_ = phi_5890_;
                                                    if _e288_ {
                                                        phi_5895_ = (_e2872_ * _e1014_);
                                                    } else {
                                                        phi_5895_ = 0f;
                                                    }
                                                    let _e2882_ = phi_5895_;
                                                    let _e2883_ = (_e2870_ == 0u);
                                                    if _e2883_ {
                                                        if (_e294_ > 0u) {
                                                            phi_5912_ = (_e2882_ + ((_e2871_ * _e2861_) + (_e2876_ * _e2868_)));
                                                            phi_5913_ = (_e2879_ + ((_e2874_ * _e2861_) + (_e2875_ * _e2868_)));
                                                        } else {
                                                            phi_5912_ = _e2882_;
                                                            phi_5913_ = _e2879_;
                                                        }
                                                        let _e2894_ = phi_5912_;
                                                        let _e2896_ = phi_5913_;
                                                        phi_5914_ = _e2894_;
                                                        phi_5915_ = _e2896_;
                                                    } else {
                                                        phi_5914_ = _e2882_;
                                                        phi_5915_ = _e2879_;
                                                    }
                                                    let _e2898_ = phi_5914_;
                                                    let _e2900_ = phi_5915_;
                                                    let _e2901_ = (_e2870_ < 1024u);
                                                    if _e2901_ {
                                                    } else {
                                                        phi_19161_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2870_] = _e2900_;
                                                    let _e2903_ = (256u + _e2870_);
                                                    let _e2904_ = (_e2903_ < 1024u);
                                                    if _e2904_ {
                                                    } else {
                                                        phi_19161_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2903_] = _e2898_;
                                                    workgroupBarrier();
                                                    phi_5930_ = _e2876_;
                                                    phi_5933_ = _e2871_;
                                                    phi_5935_ = _e2875_;
                                                    phi_5937_ = _e2874_;
                                                    phi_5939_ = 1u;
                                                    phi_5941_ = _e2898_;
                                                    phi_5943_ = _e2900_;
                                                    loop {
                                                        let _e2907_ = phi_5930_;
                                                        let _e2909_ = phi_5933_;
                                                        let _e2911_ = phi_5935_;
                                                        let _e2913_ = phi_5937_;
                                                        let _e2915_ = phi_5939_;
                                                        let _e2917_ = phi_5941_;
                                                        let _e2919_ = phi_5943_;
                                                        let _e2920_ = (_e2915_ < 256u);
                                                        if _e2920_ {
                                                            if (_e2870_ >= _e2915_) {
                                                                let _e2923_ = ((_e2870_ - _e2915_) & 255u);
                                                                if (_e2923_ < 1024u) {
                                                                } else {
                                                                    phi_19151_ = true;
                                                                    break;
                                                                }
                                                                let _e2926_ = scan_scratch[_e2923_];
                                                                let _e2927_ = (256u + _e2923_);
                                                                if (_e2927_ < 1024u) {
                                                                } else {
                                                                    phi_19151_ = true;
                                                                    break;
                                                                }
                                                                let _e2930_ = scan_scratch[_e2927_];
                                                                phi_5980_ = (((_e2909_ * _e2926_) + (_e2907_ * _e2930_)) + _e2917_);
                                                                phi_5981_ = (((_e2913_ * _e2926_) + (_e2911_ * _e2930_)) + _e2919_);
                                                            } else {
                                                                phi_5980_ = _e2917_;
                                                                phi_5981_ = _e2919_;
                                                            }
                                                            let _e2940_ = phi_5980_;
                                                            let _e2942_ = phi_5981_;
                                                            workgroupBarrier();
                                                            if _e2901_ {
                                                            } else {
                                                                phi_19151_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2870_] = _e2942_;
                                                            if _e2904_ {
                                                            } else {
                                                                phi_19151_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2903_] = _e2940_;
                                                            let _e2946_ = (_e2913_ + _e2907_);
                                                            workgroupBarrier();
                                                            phi_5931_ = ((_e2909_ * _e2911_) + (_e2907_ * _e2907_));
                                                            phi_5934_ = (_e2909_ * _e2946_);
                                                            phi_5936_ = (_e2911_ * _e2946_);
                                                            phi_5938_ = ((_e2913_ * _e2913_) + (_e2911_ * _e2909_));
                                                            phi_5940_ = (_e2915_ << bitcast<u32>(1i));
                                                            phi_5942_ = _e2940_;
                                                            phi_5944_ = _e2942_;
                                                        } else {
                                                            phi_5931_ = f32();
                                                            phi_5934_ = f32();
                                                            phi_5936_ = f32();
                                                            phi_5938_ = f32();
                                                            phi_5940_ = u32();
                                                            phi_5942_ = f32();
                                                            phi_5944_ = f32();
                                                        }
                                                        let _e2955_ = phi_5931_;
                                                        let _e2957_ = phi_5934_;
                                                        let _e2959_ = phi_5936_;
                                                        let _e2961_ = phi_5938_;
                                                        let _e2963_ = phi_5940_;
                                                        let _e2965_ = phi_5942_;
                                                        let _e2967_ = phi_5944_;
                                                        phi_5930_ = _e2955_;
                                                        phi_5933_ = _e2957_;
                                                        phi_5935_ = _e2959_;
                                                        phi_5937_ = _e2961_;
                                                        phi_5939_ = _e2963_;
                                                        phi_5941_ = _e2965_;
                                                        phi_5943_ = _e2967_;
                                                        phi_19151_ = _e2354_;
                                                        if !(_e2920_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2970_ = phi_19151_;
                                                    phi_19161_ = _e2970_;
                                                    if _e2970_ {
                                                        break;
                                                    }
                                                    if _e2883_ {
                                                        phi_6030_ = array<f32, 2>(_e2861_, _e2868_);
                                                    } else {
                                                        let _e2972_ = ((_e2870_ - 1u) & 255u);
                                                        if (_e2972_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e2975_ = scan_scratch[_e2972_];
                                                        let _e2976_ = (256u + _e2972_);
                                                        if (_e2976_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e2979_ = scan_scratch[_e2976_];
                                                        phi_6030_ = array<f32, 2>(_e2975_, _e2979_);
                                                    }
                                                    let _e2982_ = phi_6030_;
                                                    if (_e294_ > 0u) {
                                                        if (_e294_ <= 256u) {
                                                            phi_6040_ = (_e294_ - 1u);
                                                        } else {
                                                            phi_6040_ = 255u;
                                                        }
                                                        let _e2987_ = phi_6040_;
                                                        if (_e2987_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2987_) < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6087_ = vec4<f32>(_e2982_[0], _e846_.y, _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6087_ = vec4<f32>(_e846_.x, _e2982_[0], _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6087_ = vec4<f32>(_e846_.x, _e846_.y, _e2982_[0], _e846_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6087_ = vec4<f32>(_e846_.x, _e846_.y, _e846_.z, _e2982_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3014_ = phi_6087_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6099_ = vec4<f32>(_e2982_[1], _e844_.y, _e844_.z, _e844_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6099_ = vec4<f32>(_e844_.x, _e2982_[1], _e844_.z, _e844_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6099_ = vec4<f32>(_e844_.x, _e844_.y, _e2982_[1], _e844_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6099_ = vec4<f32>(_e844_.x, _e844_.y, _e844_.z, _e2982_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3038_ = phi_6099_;
                                                    if _e288_ {
                                                        let _e3039_ = (_e1014_ - _e2982_[1]);
                                                        let _e3043_ = bitcast<u32>(((_e2386_ * _e2982_[0]) + (_e2387_ * _e3039_)));
                                                        let _e3044_ = (_e3043_ & 2139095040u);
                                                        if (_e3044_ == 2139095040u) {
                                                            phi_6119_ = true;
                                                        } else {
                                                            phi_6119_ = (_e3044_ == 0u);
                                                        }
                                                        let _e3048_ = phi_6119_;
                                                        let _e3050_ = bitcast<f32>(select(_e3043_, 0u, _e3048_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_6135_ = vec4<f32>(_e3050_, _e836_.y, _e836_.z, _e836_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6135_ = vec4<f32>(_e836_.x, _e3050_, _e836_.z, _e836_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6135_ = vec4<f32>(_e836_.x, _e836_.y, _e3050_, _e836_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6135_ = vec4<f32>(_e836_.x, _e836_.y, _e836_.z, _e3050_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3073_ = phi_6135_;
                                                        let _e3078_ = bitcast<u32>(((_e2982_[1] + (_e2387_ * _e2982_[0])) + (_e2388_ * _e3039_)));
                                                        let _e3079_ = (_e3078_ & 2139095040u);
                                                        if (_e3079_ == 2139095040u) {
                                                            phi_6152_ = true;
                                                        } else {
                                                            phi_6152_ = (_e3079_ == 0u);
                                                        }
                                                        let _e3083_ = phi_6152_;
                                                        let _e3085_ = bitcast<f32>(select(_e3078_, 0u, _e3083_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_6168_ = vec4<f32>(_e3085_, _e838_.y, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6168_ = vec4<f32>(_e838_.x, _e3085_, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6168_ = vec4<f32>(_e838_.x, _e838_.y, _e3085_, _e838_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6168_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e3085_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3108_ = phi_6168_;
                                                        phi_6169_ = _e3073_;
                                                        phi_6170_ = _e3108_;
                                                    } else {
                                                        phi_6169_ = _e836_;
                                                        phi_6170_ = _e838_;
                                                    }
                                                    let _e3110_ = phi_6169_;
                                                    let _e3112_ = phi_6170_;
                                                    phi_19164_ = _e2970_;
                                                    phi_6735_ = _e832_;
                                                    phi_6736_ = _e834_;
                                                    phi_6737_ = _e3110_;
                                                    phi_6738_ = _e3112_;
                                                    phi_6739_ = _e840_;
                                                    phi_6740_ = _e842_;
                                                    phi_6741_ = _e3038_;
                                                    phi_6742_ = _e3014_;
                                                } else {
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6181_ = _e807_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6181_ = _e807_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6181_ = _e807_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6181_ = _e807_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2395_ = phi_6181_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6192_ = _e814_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6192_ = _e814_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6192_ = _e814_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6192_ = _e814_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2402_ = phi_6192_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6204_ = _e821_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6204_ = _e821_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6204_ = _e821_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6204_ = _e821_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2410_ = phi_6204_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6215_ = _e828_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6215_ = _e828_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6215_ = _e828_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6215_ = _e828_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2417_ = phi_6215_;
                                                    let _e2419_ = (_e105_ & 255u);
                                                    let _e2420_ = (_e2387_ + _e2387_);
                                                    let _e2421_ = (_e2388_ + _e2388_);
                                                    let _e2423_ = ((_e2386_ + _e2386_) - 1f);
                                                    let _e2424_ = -(_e2420_);
                                                    let _e2425_ = (1f - _e2421_);
                                                    if _e288_ {
                                                        phi_6228_ = (_e2420_ * _e1014_);
                                                    } else {
                                                        phi_6228_ = 0f;
                                                    }
                                                    let _e2428_ = phi_6228_;
                                                    if _e288_ {
                                                        phi_6233_ = (_e2421_ * _e1014_);
                                                    } else {
                                                        phi_6233_ = 0f;
                                                    }
                                                    let _e2431_ = phi_6233_;
                                                    if _e288_ {
                                                        phi_6238_ = (_e2420_ * _e1027_);
                                                    } else {
                                                        phi_6238_ = 0f;
                                                    }
                                                    let _e2434_ = phi_6238_;
                                                    if _e288_ {
                                                        phi_6243_ = (_e2421_ * _e1027_);
                                                    } else {
                                                        phi_6243_ = 0f;
                                                    }
                                                    let _e2437_ = phi_6243_;
                                                    let _e2438_ = (_e2419_ == 0u);
                                                    if _e2438_ {
                                                        if (_e294_ > 0u) {
                                                            phi_6268_ = (_e2437_ + ((_e2420_ * _e2410_) + (_e2425_ * _e2417_)));
                                                            phi_6269_ = (_e2434_ + ((_e2423_ * _e2410_) + (_e2424_ * _e2417_)));
                                                            phi_6270_ = (_e2431_ + ((_e2420_ * _e2395_) + (_e2425_ * _e2402_)));
                                                            phi_6271_ = (_e2428_ + ((_e2423_ * _e2395_) + (_e2424_ * _e2402_)));
                                                        } else {
                                                            phi_6268_ = _e2437_;
                                                            phi_6269_ = _e2434_;
                                                            phi_6270_ = _e2431_;
                                                            phi_6271_ = _e2428_;
                                                        }
                                                        let _e2457_ = phi_6268_;
                                                        let _e2459_ = phi_6269_;
                                                        let _e2461_ = phi_6270_;
                                                        let _e2463_ = phi_6271_;
                                                        phi_6272_ = _e2457_;
                                                        phi_6273_ = _e2459_;
                                                        phi_6274_ = _e2461_;
                                                        phi_6275_ = _e2463_;
                                                    } else {
                                                        phi_6272_ = _e2437_;
                                                        phi_6273_ = _e2434_;
                                                        phi_6274_ = _e2431_;
                                                        phi_6275_ = _e2428_;
                                                    }
                                                    let _e2465_ = phi_6272_;
                                                    let _e2467_ = phi_6273_;
                                                    let _e2469_ = phi_6274_;
                                                    let _e2471_ = phi_6275_;
                                                    let _e2472_ = (_e2419_ < 1024u);
                                                    if _e2472_ {
                                                    } else {
                                                        phi_19161_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2419_] = _e2471_;
                                                    let _e2474_ = (256u + _e2419_);
                                                    let _e2475_ = (_e2474_ < 1024u);
                                                    if _e2475_ {
                                                    } else {
                                                        phi_19161_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2474_] = _e2469_;
                                                    let _e2477_ = (512u + _e2419_);
                                                    let _e2478_ = (_e2477_ < 1024u);
                                                    if _e2478_ {
                                                    } else {
                                                        phi_19161_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2477_] = _e2467_;
                                                    let _e2480_ = (768u + _e2419_);
                                                    let _e2481_ = (_e2480_ < 1024u);
                                                    if _e2481_ {
                                                    } else {
                                                        phi_19161_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2480_] = _e2465_;
                                                    workgroupBarrier();
                                                    phi_6304_ = _e2425_;
                                                    phi_6307_ = _e2420_;
                                                    phi_6309_ = _e2424_;
                                                    phi_6311_ = _e2423_;
                                                    phi_6313_ = 1u;
                                                    phi_6315_ = _e2465_;
                                                    phi_6317_ = _e2467_;
                                                    phi_6319_ = _e2469_;
                                                    phi_6321_ = _e2471_;
                                                    loop {
                                                        let _e2484_ = phi_6304_;
                                                        let _e2486_ = phi_6307_;
                                                        let _e2488_ = phi_6309_;
                                                        let _e2490_ = phi_6311_;
                                                        let _e2492_ = phi_6313_;
                                                        let _e2494_ = phi_6315_;
                                                        let _e2496_ = phi_6317_;
                                                        let _e2498_ = phi_6319_;
                                                        let _e2500_ = phi_6321_;
                                                        let _e2501_ = (_e2492_ < 256u);
                                                        if _e2501_ {
                                                            if (_e2419_ >= _e2492_) {
                                                                let _e2504_ = ((_e2419_ - _e2492_) & 255u);
                                                                if (_e2504_ < 1024u) {
                                                                } else {
                                                                    phi_19114_ = true;
                                                                    break;
                                                                }
                                                                let _e2507_ = scan_scratch[_e2504_];
                                                                let _e2508_ = (256u + _e2504_);
                                                                if (_e2508_ < 1024u) {
                                                                } else {
                                                                    phi_19114_ = true;
                                                                    break;
                                                                }
                                                                let _e2511_ = scan_scratch[_e2508_];
                                                                let _e2512_ = (512u + _e2504_);
                                                                if (_e2512_ < 1024u) {
                                                                } else {
                                                                    phi_19114_ = true;
                                                                    break;
                                                                }
                                                                let _e2515_ = scan_scratch[_e2512_];
                                                                let _e2516_ = (768u + _e2504_);
                                                                if (_e2516_ < 1024u) {
                                                                } else {
                                                                    phi_19114_ = true;
                                                                    break;
                                                                }
                                                                let _e2519_ = scan_scratch[_e2516_];
                                                                phi_6382_ = (((_e2486_ * _e2515_) + (_e2484_ * _e2519_)) + _e2494_);
                                                                phi_6383_ = (((_e2490_ * _e2515_) + (_e2488_ * _e2519_)) + _e2496_);
                                                                phi_6384_ = (((_e2486_ * _e2507_) + (_e2484_ * _e2511_)) + _e2498_);
                                                                phi_6385_ = (((_e2490_ * _e2507_) + (_e2488_ * _e2511_)) + _e2500_);
                                                            } else {
                                                                phi_6382_ = _e2494_;
                                                                phi_6383_ = _e2496_;
                                                                phi_6384_ = _e2498_;
                                                                phi_6385_ = _e2500_;
                                                            }
                                                            let _e2537_ = phi_6382_;
                                                            let _e2539_ = phi_6383_;
                                                            let _e2541_ = phi_6384_;
                                                            let _e2543_ = phi_6385_;
                                                            workgroupBarrier();
                                                            if _e2472_ {
                                                            } else {
                                                                phi_19114_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2419_] = _e2543_;
                                                            if _e2475_ {
                                                            } else {
                                                                phi_19114_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2474_] = _e2541_;
                                                            if _e2478_ {
                                                            } else {
                                                                phi_19114_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2477_] = _e2539_;
                                                            if _e2481_ {
                                                            } else {
                                                                phi_19114_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2480_] = _e2537_;
                                                            let _e2547_ = (_e2490_ + _e2484_);
                                                            workgroupBarrier();
                                                            phi_6305_ = ((_e2486_ * _e2488_) + (_e2484_ * _e2484_));
                                                            phi_6308_ = (_e2486_ * _e2547_);
                                                            phi_6310_ = (_e2488_ * _e2547_);
                                                            phi_6312_ = ((_e2490_ * _e2490_) + (_e2488_ * _e2486_));
                                                            phi_6314_ = (_e2492_ << bitcast<u32>(1i));
                                                            phi_6316_ = _e2537_;
                                                            phi_6318_ = _e2539_;
                                                            phi_6320_ = _e2541_;
                                                            phi_6322_ = _e2543_;
                                                        } else {
                                                            phi_6305_ = f32();
                                                            phi_6308_ = f32();
                                                            phi_6310_ = f32();
                                                            phi_6312_ = f32();
                                                            phi_6314_ = u32();
                                                            phi_6316_ = f32();
                                                            phi_6318_ = f32();
                                                            phi_6320_ = f32();
                                                            phi_6322_ = f32();
                                                        }
                                                        let _e2556_ = phi_6305_;
                                                        let _e2558_ = phi_6308_;
                                                        let _e2560_ = phi_6310_;
                                                        let _e2562_ = phi_6312_;
                                                        let _e2564_ = phi_6314_;
                                                        let _e2566_ = phi_6316_;
                                                        let _e2568_ = phi_6318_;
                                                        let _e2570_ = phi_6320_;
                                                        let _e2572_ = phi_6322_;
                                                        phi_6304_ = _e2556_;
                                                        phi_6307_ = _e2558_;
                                                        phi_6309_ = _e2560_;
                                                        phi_6311_ = _e2562_;
                                                        phi_6313_ = _e2564_;
                                                        phi_6315_ = _e2566_;
                                                        phi_6317_ = _e2568_;
                                                        phi_6319_ = _e2570_;
                                                        phi_6321_ = _e2572_;
                                                        phi_19114_ = _e2354_;
                                                        if !(_e2501_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2575_ = phi_19114_;
                                                    phi_19161_ = _e2575_;
                                                    if _e2575_ {
                                                        break;
                                                    }
                                                    if _e2438_ {
                                                        phi_6465_ = array<f32, 2>(_e2410_, _e2417_);
                                                        phi_6466_ = array<f32, 2>(_e2395_, _e2402_);
                                                    } else {
                                                        let _e2577_ = ((_e2419_ - 1u) & 255u);
                                                        if (_e2577_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e2580_ = scan_scratch[_e2577_];
                                                        let _e2581_ = (256u + _e2577_);
                                                        if (_e2581_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e2584_ = scan_scratch[_e2581_];
                                                        let _e2586_ = (512u + _e2577_);
                                                        if (_e2586_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e2589_ = scan_scratch[_e2586_];
                                                        let _e2590_ = (768u + _e2577_);
                                                        if (_e2590_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        let _e2593_ = scan_scratch[_e2590_];
                                                        phi_6465_ = array<f32, 2>(_e2589_, _e2593_);
                                                        phi_6466_ = array<f32, 2>(_e2580_, _e2584_);
                                                    }
                                                    let _e2596_ = phi_6465_;
                                                    let _e2598_ = phi_6466_;
                                                    if (_e294_ > 0u) {
                                                        if (_e294_ <= 256u) {
                                                            phi_6476_ = (_e294_ - 1u);
                                                        } else {
                                                            phi_6476_ = 255u;
                                                        }
                                                        let _e2603_ = phi_6476_;
                                                        if (_e2603_ < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2603_) < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        if ((512u + _e2603_) < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                        if ((768u + _e2603_) < 1024u) {
                                                        } else {
                                                            phi_19161_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6559_ = vec4<f32>(_e2598_[0], _e846_.y, _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6559_ = vec4<f32>(_e846_.x, _e2598_[0], _e846_.z, _e846_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6559_ = vec4<f32>(_e846_.x, _e846_.y, _e2598_[0], _e846_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6559_ = vec4<f32>(_e846_.x, _e846_.y, _e846_.z, _e2598_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2634_ = phi_6559_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6571_ = vec4<f32>(_e2598_[1], _e844_.y, _e844_.z, _e844_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6571_ = vec4<f32>(_e844_.x, _e2598_[1], _e844_.z, _e844_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6571_ = vec4<f32>(_e844_.x, _e844_.y, _e2598_[1], _e844_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6571_ = vec4<f32>(_e844_.x, _e844_.y, _e844_.z, _e2598_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2658_ = phi_6571_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6583_ = vec4<f32>(_e2596_[0], _e842_.y, _e842_.z, _e842_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6583_ = vec4<f32>(_e842_.x, _e2596_[0], _e842_.z, _e842_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6583_ = vec4<f32>(_e842_.x, _e842_.y, _e2596_[0], _e842_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6583_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e2596_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2682_ = phi_6583_;
                                                    switch bitcast<i32>(_e850_) {
                                                        case 0: {
                                                            phi_6595_ = vec4<f32>(_e2596_[1], _e840_.y, _e840_.z, _e840_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6595_ = vec4<f32>(_e840_.x, _e2596_[1], _e840_.z, _e840_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6595_ = vec4<f32>(_e840_.x, _e840_.y, _e2596_[1], _e840_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6595_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e2596_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2706_ = phi_6595_;
                                                    if _e288_ {
                                                        let _e2707_ = (_e1014_ - _e2598_[1]);
                                                        let _e2711_ = bitcast<u32>(((_e2386_ * _e2598_[0]) + (_e2387_ * _e2707_)));
                                                        let _e2712_ = (_e2711_ & 2139095040u);
                                                        if (_e2712_ == 2139095040u) {
                                                            phi_6615_ = true;
                                                        } else {
                                                            phi_6615_ = (_e2712_ == 0u);
                                                        }
                                                        let _e2716_ = phi_6615_;
                                                        let _e2718_ = bitcast<f32>(select(_e2711_, 0u, _e2716_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_6631_ = vec4<f32>(_e2718_, _e836_.y, _e836_.z, _e836_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6631_ = vec4<f32>(_e836_.x, _e2718_, _e836_.z, _e836_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6631_ = vec4<f32>(_e836_.x, _e836_.y, _e2718_, _e836_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6631_ = vec4<f32>(_e836_.x, _e836_.y, _e836_.z, _e2718_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2741_ = phi_6631_;
                                                        let _e2746_ = bitcast<u32>(((_e2598_[1] + (_e2387_ * _e2598_[0])) + (_e2388_ * _e2707_)));
                                                        let _e2747_ = (_e2746_ & 2139095040u);
                                                        if (_e2747_ == 2139095040u) {
                                                            phi_6648_ = true;
                                                        } else {
                                                            phi_6648_ = (_e2747_ == 0u);
                                                        }
                                                        let _e2751_ = phi_6648_;
                                                        let _e2753_ = bitcast<f32>(select(_e2746_, 0u, _e2751_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_6664_ = vec4<f32>(_e2753_, _e838_.y, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6664_ = vec4<f32>(_e838_.x, _e2753_, _e838_.z, _e838_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6664_ = vec4<f32>(_e838_.x, _e838_.y, _e2753_, _e838_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6664_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e2753_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2776_ = phi_6664_;
                                                        let _e2777_ = (_e1027_ - _e2596_[1]);
                                                        let _e2781_ = bitcast<u32>(((_e2386_ * _e2596_[0]) + (_e2387_ * _e2777_)));
                                                        let _e2782_ = (_e2781_ & 2139095040u);
                                                        if (_e2782_ == 2139095040u) {
                                                            phi_6681_ = true;
                                                        } else {
                                                            phi_6681_ = (_e2782_ == 0u);
                                                        }
                                                        let _e2786_ = phi_6681_;
                                                        let _e2788_ = bitcast<f32>(select(_e2781_, 0u, _e2786_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_6697_ = vec4<f32>(_e2788_, _e832_.y, _e832_.z, _e832_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6697_ = vec4<f32>(_e832_.x, _e2788_, _e832_.z, _e832_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6697_ = vec4<f32>(_e832_.x, _e832_.y, _e2788_, _e832_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6697_ = vec4<f32>(_e832_.x, _e832_.y, _e832_.z, _e2788_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2811_ = phi_6697_;
                                                        let _e2816_ = bitcast<u32>(((_e2596_[1] + (_e2387_ * _e2596_[0])) + (_e2388_ * _e2777_)));
                                                        let _e2817_ = (_e2816_ & 2139095040u);
                                                        if (_e2817_ == 2139095040u) {
                                                            phi_6714_ = true;
                                                        } else {
                                                            phi_6714_ = (_e2817_ == 0u);
                                                        }
                                                        let _e2821_ = phi_6714_;
                                                        let _e2823_ = bitcast<f32>(select(_e2816_, 0u, _e2821_));
                                                        switch bitcast<i32>(_e850_) {
                                                            case 0: {
                                                                phi_6730_ = vec4<f32>(_e2823_, _e834_.y, _e834_.z, _e834_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6730_ = vec4<f32>(_e834_.x, _e2823_, _e834_.z, _e834_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6730_ = vec4<f32>(_e834_.x, _e834_.y, _e2823_, _e834_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6730_ = vec4<f32>(_e834_.x, _e834_.y, _e834_.z, _e2823_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2846_ = phi_6730_;
                                                        phi_6731_ = _e2811_;
                                                        phi_6732_ = _e2846_;
                                                        phi_6733_ = _e2741_;
                                                        phi_6734_ = _e2776_;
                                                    } else {
                                                        phi_6731_ = _e832_;
                                                        phi_6732_ = _e834_;
                                                        phi_6733_ = _e836_;
                                                        phi_6734_ = _e838_;
                                                    }
                                                    let _e2848_ = phi_6731_;
                                                    let _e2850_ = phi_6732_;
                                                    let _e2852_ = phi_6733_;
                                                    let _e2854_ = phi_6734_;
                                                    phi_19164_ = _e2575_;
                                                    phi_6735_ = _e2848_;
                                                    phi_6736_ = _e2850_;
                                                    phi_6737_ = _e2852_;
                                                    phi_6738_ = _e2854_;
                                                    phi_6739_ = _e2706_;
                                                    phi_6740_ = _e2682_;
                                                    phi_6741_ = _e2658_;
                                                    phi_6742_ = _e2634_;
                                                }
                                                let _e3114_ = phi_19164_;
                                                let _e3116_ = phi_6735_;
                                                let _e3118_ = phi_6736_;
                                                let _e3120_ = phi_6737_;
                                                let _e3122_ = phi_6738_;
                                                let _e3124_ = phi_6739_;
                                                let _e3126_ = phi_6740_;
                                                let _e3128_ = phi_6741_;
                                                let _e3130_ = phi_6742_;
                                                phi_19163_ = _e3114_;
                                                phi_6743_ = _e3116_;
                                                phi_6744_ = _e3118_;
                                                phi_6745_ = _e3120_;
                                                phi_6746_ = _e3122_;
                                                phi_6747_ = _e3124_;
                                                phi_6748_ = _e3126_;
                                                phi_6749_ = _e3128_;
                                                phi_6750_ = _e3130_;
                                            } else {
                                                phi_19163_ = _e2354_;
                                                phi_6743_ = _e2356_;
                                                phi_6744_ = _e2358_;
                                                phi_6745_ = _e2360_;
                                                phi_6746_ = _e2362_;
                                                phi_6747_ = _e2364_;
                                                phi_6748_ = _e2366_;
                                                phi_6749_ = _e2368_;
                                                phi_6750_ = _e2370_;
                                            }
                                            let _e3132_ = phi_19163_;
                                            let _e3134_ = phi_6743_;
                                            let _e3136_ = phi_6744_;
                                            let _e3138_ = phi_6745_;
                                            let _e3140_ = phi_6746_;
                                            let _e3142_ = phi_6747_;
                                            let _e3144_ = phi_6748_;
                                            let _e3146_ = phi_6749_;
                                            let _e3148_ = phi_6750_;
                                            phi_19162_ = _e3132_;
                                            phi_2422_ = _e3134_;
                                            phi_2425_ = _e3136_;
                                            phi_2427_ = _e3138_;
                                            phi_2429_ = _e3140_;
                                            phi_2431_ = _e3142_;
                                            phi_2433_ = _e3144_;
                                            phi_2435_ = _e3146_;
                                            phi_2437_ = _e3148_;
                                            phi_2439_ = (_e848_ + 1u);
                                        } else {
                                            phi_19162_ = _e830_;
                                            phi_2422_ = vec4<f32>();
                                            phi_2425_ = vec4<f32>();
                                            phi_2427_ = vec4<f32>();
                                            phi_2429_ = vec4<f32>();
                                            phi_2431_ = vec4<f32>();
                                            phi_2433_ = vec4<f32>();
                                            phi_2435_ = vec4<f32>();
                                            phi_2437_ = vec4<f32>();
                                            phi_2439_ = u32();
                                        }
                                        let _e3151_ = phi_19162_;
                                        let _e3153_ = phi_2422_;
                                        let _e3155_ = phi_2425_;
                                        let _e3157_ = phi_2427_;
                                        let _e3159_ = phi_2429_;
                                        let _e3161_ = phi_2431_;
                                        let _e3163_ = phi_2433_;
                                        let _e3165_ = phi_2435_;
                                        let _e3167_ = phi_2437_;
                                        let _e3169_ = phi_2439_;
                                        phi_18782_ = _e3151_;
                                        phi_2421_ = _e3153_;
                                        phi_2424_ = _e3155_;
                                        phi_2426_ = _e3157_;
                                        phi_2428_ = _e3159_;
                                        phi_2430_ = _e3161_;
                                        phi_2432_ = _e3163_;
                                        phi_2434_ = _e3165_;
                                        phi_2436_ = _e3167_;
                                        phi_2438_ = _e3169_;
                                        phi_19161_ = _e3151_;
                                        if !(_e849_) {
                                            break;
                                        }
                                    }
                                    let _e3172_ = phi_19161_;
                                    if _e3172_ {
                                        break;
                                    }
                                    if _e288_ {
                                        if (_e282_ == 2u) {
                                            let _e4052_ = (_e296_ * select(6u, 3u, _e131_));
                                            let _e4053_ = (_e4052_ < _e97_);
                                            if _e4053_ {
                                                if _e4053_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4056_ = upstream_adjs.member[_e4052_];
                                                phi_6772_ = _e4056_;
                                            } else {
                                                phi_6772_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4058_ = phi_6772_;
                                            let _e4059_ = (_e4052_ + 1u);
                                            let _e4060_ = (_e4059_ < _e97_);
                                            if _e4060_ {
                                                if _e4060_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4063_ = upstream_adjs.member[_e4059_];
                                                phi_6785_ = _e4063_;
                                            } else {
                                                phi_6785_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4065_ = phi_6785_;
                                            let _e4066_ = (_e4052_ + 2u);
                                            let _e4067_ = (_e4066_ < _e97_);
                                            if _e4067_ {
                                                if _e4067_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4070_ = upstream_adjs.member[_e4066_];
                                                phi_6798_ = _e4070_;
                                            } else {
                                                phi_6798_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4072_ = phi_6798_;
                                            if _e131_ {
                                                phi_6841_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_6842_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_6843_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e4073_ = (_e4052_ + 3u);
                                                let _e4074_ = (_e4073_ < _e97_);
                                                if _e4074_ {
                                                    if _e4074_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4077_ = upstream_adjs.member[_e4073_];
                                                    phi_6814_ = _e4077_;
                                                } else {
                                                    phi_6814_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4079_ = phi_6814_;
                                                let _e4080_ = (_e4052_ + 4u);
                                                let _e4081_ = (_e4080_ < _e97_);
                                                if _e4081_ {
                                                    if _e4081_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4084_ = upstream_adjs.member[_e4080_];
                                                    phi_6827_ = _e4084_;
                                                } else {
                                                    phi_6827_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4086_ = phi_6827_;
                                                let _e4087_ = (_e4052_ + 5u);
                                                let _e4088_ = (_e4087_ < _e97_);
                                                if _e4088_ {
                                                    if _e4088_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4091_ = upstream_adjs.member[_e4087_];
                                                    phi_6840_ = _e4091_;
                                                } else {
                                                    phi_6840_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4093_ = phi_6840_;
                                                phi_6841_ = _e4086_;
                                                phi_6842_ = _e4079_;
                                                phi_6843_ = _e4093_;
                                            }
                                            let _e4095_ = phi_6841_;
                                            let _e4097_ = phi_6842_;
                                            let _e4099_ = phi_6843_;
                                            phi_8229_ = _e4095_;
                                            phi_8230_ = _e4097_;
                                            phi_8231_ = _e4065_;
                                            phi_8232_ = _e4058_;
                                            phi_8233_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8234_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8235_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8236_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8237_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8238_ = 0f;
                                            phi_8239_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            phi_8240_ = _e4099_;
                                            phi_8241_ = _e4072_;
                                        } else {
                                            let _e3174_ = (_e296_ * _e283_);
                                            let _e3175_ = (_e3174_ < _e97_);
                                            if _e3175_ {
                                                if _e3175_ {
                                                } else {
                                                    break;
                                                }
                                                let _e3178_ = upstream_adjs.member[_e3174_];
                                                phi_6856_ = _e3178_;
                                            } else {
                                                phi_6856_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e3180_ = phi_6856_;
                                            if _e131_ {
                                                phi_6873_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3181_ = (_e3174_ + 1u);
                                                let _e3182_ = (_e3181_ < _e97_);
                                                if _e3182_ {
                                                    if _e3182_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e3185_ = upstream_adjs.member[_e3181_];
                                                    phi_6872_ = _e3185_;
                                                } else {
                                                    phi_6872_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e3187_ = phi_6872_;
                                                phi_6873_ = _e3187_;
                                            }
                                            let _e3189_ = phi_6873_;
                                            let _e3204_ = local;
                                            let _e3209_ = local_1_;
                                            let _e3214_ = local_2_;
                                            let _e3219_ = local_3_;
                                            let _e3228_ = local_4_;
                                            let _e3233_ = local_5_;
                                            let _e3238_ = local_6_;
                                            let _e3243_ = local_7_;
                                            let _e3250_ = bitcast<u32>((((_e197_.x * _e720_.x) + (_e183_.x * _e3204_.x)) + (_e190_.x * _e3228_.x)));
                                            let _e3251_ = (_e3250_ & 2139095040u);
                                            if (_e3251_ == 2139095040u) {
                                                phi_6928_ = true;
                                            } else {
                                                phi_6928_ = (_e3251_ == 0u);
                                            }
                                            let _e3255_ = phi_6928_;
                                            let _e3258_ = bitcast<u32>((((_e197_.y * _e720_.y) + (_e183_.y * _e3209_.y)) + (_e190_.y * _e3233_.y)));
                                            let _e3259_ = (_e3258_ & 2139095040u);
                                            if (_e3259_ == 2139095040u) {
                                                phi_6944_ = true;
                                            } else {
                                                phi_6944_ = (_e3259_ == 0u);
                                            }
                                            let _e3263_ = phi_6944_;
                                            let _e3266_ = bitcast<u32>((((_e197_.z * _e720_.z) + (_e183_.z * _e3214_.z)) + (_e190_.z * _e3238_.z)));
                                            let _e3267_ = (_e3266_ & 2139095040u);
                                            if (_e3267_ == 2139095040u) {
                                                phi_6960_ = true;
                                            } else {
                                                phi_6960_ = (_e3267_ == 0u);
                                            }
                                            let _e3271_ = phi_6960_;
                                            let _e3274_ = bitcast<u32>((((_e197_.w * _e720_.w) + (_e183_.w * _e3219_.w)) + (_e190_.w * _e3243_.w)));
                                            let _e3275_ = (_e3274_ & 2139095040u);
                                            if (_e3275_ == 2139095040u) {
                                                phi_6976_ = true;
                                            } else {
                                                phi_6976_ = (_e3275_ == 0u);
                                            }
                                            let _e3279_ = phi_6976_;
                                            if _e131_ {
                                                phi_7094_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3291_ = local_8_;
                                                let _e3295_ = local_9_;
                                                let _e3299_ = local_10_;
                                                let _e3303_ = local_11_;
                                                let _e3311_ = local_12_;
                                                let _e3315_ = local_13_;
                                                let _e3319_ = local_14_;
                                                let _e3323_ = local_15_;
                                                let _e3330_ = bitcast<u32>((((_e197_.x * _e718_.x) + (_e183_.x * _e3291_.x)) + (_e190_.x * _e3311_.x)));
                                                let _e3331_ = (_e3330_ & 2139095040u);
                                                if (_e3331_ == 2139095040u) {
                                                    phi_7039_ = true;
                                                } else {
                                                    phi_7039_ = (_e3331_ == 0u);
                                                }
                                                let _e3335_ = phi_7039_;
                                                let _e3338_ = bitcast<u32>((((_e197_.y * _e718_.y) + (_e183_.y * _e3295_.y)) + (_e190_.y * _e3315_.y)));
                                                let _e3339_ = (_e3338_ & 2139095040u);
                                                if (_e3339_ == 2139095040u) {
                                                    phi_7055_ = true;
                                                } else {
                                                    phi_7055_ = (_e3339_ == 0u);
                                                }
                                                let _e3343_ = phi_7055_;
                                                let _e3346_ = bitcast<u32>((((_e197_.z * _e718_.z) + (_e183_.z * _e3299_.z)) + (_e190_.z * _e3319_.z)));
                                                let _e3347_ = (_e3346_ & 2139095040u);
                                                if (_e3347_ == 2139095040u) {
                                                    phi_7071_ = true;
                                                } else {
                                                    phi_7071_ = (_e3347_ == 0u);
                                                }
                                                let _e3351_ = phi_7071_;
                                                let _e3354_ = bitcast<u32>((((_e197_.w * _e718_.w) + (_e183_.w * _e3303_.w)) + (_e190_.w * _e3323_.w)));
                                                let _e3355_ = (_e3354_ & 2139095040u);
                                                if (_e3355_ == 2139095040u) {
                                                    phi_7087_ = true;
                                                } else {
                                                    phi_7087_ = (_e3355_ == 0u);
                                                }
                                                let _e3359_ = phi_7087_;
                                                phi_7094_ = vec4<f32>(bitcast<f32>(select(_e3330_, 0u, _e3335_)), bitcast<f32>(select(_e3338_, 0u, _e3343_)), bitcast<f32>(select(_e3346_, 0u, _e3351_)), bitcast<f32>(select(_e3354_, 0u, _e3359_)));
                                            }
                                            let _e3364_ = phi_7094_;
                                            let _e3365_ = bitcast<u32>(bitcast<f32>(select(_e3250_, 0u, _e3255_)));
                                            let _e3366_ = (_e3365_ & 2139095040u);
                                            if (_e3366_ == 2139095040u) {
                                                phi_7105_ = true;
                                            } else {
                                                phi_7105_ = (_e3366_ == 0u);
                                            }
                                            let _e3370_ = phi_7105_;
                                            let _e3372_ = bitcast<f32>(select(_e3365_, 0u, _e3370_));
                                            let _e3373_ = bitcast<u32>(bitcast<f32>(select(_e3258_, 0u, _e3263_)));
                                            let _e3374_ = (_e3373_ & 2139095040u);
                                            if (_e3374_ == 2139095040u) {
                                                phi_7121_ = true;
                                            } else {
                                                phi_7121_ = (_e3374_ == 0u);
                                            }
                                            let _e3378_ = phi_7121_;
                                            let _e3380_ = bitcast<f32>(select(_e3373_, 0u, _e3378_));
                                            let _e3381_ = bitcast<u32>(bitcast<f32>(select(_e3266_, 0u, _e3271_)));
                                            let _e3382_ = (_e3381_ & 2139095040u);
                                            if (_e3382_ == 2139095040u) {
                                                phi_7137_ = true;
                                            } else {
                                                phi_7137_ = (_e3382_ == 0u);
                                            }
                                            let _e3386_ = phi_7137_;
                                            let _e3388_ = bitcast<f32>(select(_e3381_, 0u, _e3386_));
                                            let _e3389_ = bitcast<u32>(bitcast<f32>(select(_e3274_, 0u, _e3279_)));
                                            let _e3390_ = (_e3389_ & 2139095040u);
                                            if (_e3390_ == 2139095040u) {
                                                phi_7153_ = true;
                                            } else {
                                                phi_7153_ = (_e3390_ == 0u);
                                            }
                                            let _e3394_ = phi_7153_;
                                            let _e3396_ = bitcast<f32>(select(_e3389_, 0u, _e3394_));
                                            if _e131_ {
                                                phi_8001_ = type_22_(array<vec4<f32>, 4>((_e3180_ * _e3372_), (_e3180_ * _e3380_), (_e3180_ * _e3388_), (_e3180_ * _e3396_)), vec4<f32>(((((_e3180_.x * _e204_.x) + (_e3180_.y * _e204_.y)) + (_e3180_.z * _e204_.z)) + (_e3180_.w * _e204_.w)), ((((_e3180_.x * _e211_.x) + (_e3180_.y * _e211_.y)) + (_e3180_.z * _e211_.z)) + (_e3180_.w * _e211_.w)), ((((_e3180_.x * _e218_.x) + (_e3180_.y * _e218_.y)) + (_e3180_.z * _e218_.z)) + (_e3180_.w * _e218_.w)), ((((_e3180_.x * _e225_.x) + (_e3180_.y * _e225_.y)) + (_e3180_.z * _e225_.z)) + (_e3180_.w * _e225_.w))), vec4<f32>(0f, 0f, 0f, 0f), 0f);
                                            } else {
                                                let _e3398_ = bitcast<u32>(_e3364_.x);
                                                let _e3399_ = (_e3398_ & 2139095040u);
                                                if (_e3399_ == 2139095040u) {
                                                    phi_7240_ = true;
                                                } else {
                                                    phi_7240_ = (_e3399_ == 0u);
                                                }
                                                let _e3403_ = phi_7240_;
                                                let _e3405_ = bitcast<f32>(select(_e3398_, 0u, _e3403_));
                                                let _e3407_ = bitcast<u32>(_e3364_.y);
                                                let _e3408_ = (_e3407_ & 2139095040u);
                                                if (_e3408_ == 2139095040u) {
                                                    phi_7257_ = true;
                                                } else {
                                                    phi_7257_ = (_e3408_ == 0u);
                                                }
                                                let _e3412_ = phi_7257_;
                                                let _e3414_ = bitcast<f32>(select(_e3407_, 0u, _e3412_));
                                                let _e3416_ = bitcast<u32>(_e3364_.z);
                                                let _e3417_ = (_e3416_ & 2139095040u);
                                                if (_e3417_ == 2139095040u) {
                                                    phi_7274_ = true;
                                                } else {
                                                    phi_7274_ = (_e3417_ == 0u);
                                                }
                                                let _e3421_ = phi_7274_;
                                                let _e3423_ = bitcast<f32>(select(_e3416_, 0u, _e3421_));
                                                let _e3425_ = bitcast<u32>(_e3364_.w);
                                                let _e3426_ = (_e3425_ & 2139095040u);
                                                if (_e3426_ == 2139095040u) {
                                                    phi_7291_ = true;
                                                } else {
                                                    phi_7291_ = (_e3426_ == 0u);
                                                }
                                                let _e3430_ = phi_7291_;
                                                let _e3432_ = bitcast<f32>(select(_e3425_, 0u, _e3430_));
                                                let _e3433_ = bitcast<u32>(_e3372_);
                                                let _e3434_ = (_e3433_ & 2139095040u);
                                                if (_e3434_ == 2139095040u) {
                                                    phi_7307_ = true;
                                                } else {
                                                    phi_7307_ = (_e3434_ == 0u);
                                                }
                                                let _e3438_ = phi_7307_;
                                                let _e3440_ = bitcast<f32>(select(_e3433_, 0u, _e3438_));
                                                let _e3441_ = bitcast<u32>(_e3380_);
                                                let _e3442_ = (_e3441_ & 2139095040u);
                                                if (_e3442_ == 2139095040u) {
                                                    phi_7323_ = true;
                                                } else {
                                                    phi_7323_ = (_e3442_ == 0u);
                                                }
                                                let _e3446_ = phi_7323_;
                                                let _e3448_ = bitcast<f32>(select(_e3441_, 0u, _e3446_));
                                                let _e3449_ = bitcast<u32>(_e3388_);
                                                let _e3450_ = (_e3449_ & 2139095040u);
                                                if (_e3450_ == 2139095040u) {
                                                    phi_7339_ = true;
                                                } else {
                                                    phi_7339_ = (_e3450_ == 0u);
                                                }
                                                let _e3454_ = phi_7339_;
                                                let _e3456_ = bitcast<f32>(select(_e3449_, 0u, _e3454_));
                                                let _e3457_ = bitcast<u32>(_e3396_);
                                                let _e3458_ = (_e3457_ & 2139095040u);
                                                if (_e3458_ == 2139095040u) {
                                                    phi_7355_ = true;
                                                } else {
                                                    phi_7355_ = (_e3458_ == 0u);
                                                }
                                                let _e3462_ = phi_7355_;
                                                let _e3464_ = bitcast<f32>(select(_e3457_, 0u, _e3462_));
                                                let _e3509_ = bitcast<u32>((((_e204_.x * _e3440_) + (_e211_.x * _e3448_)) + ((_e218_.x * _e3456_) + (_e225_.x * _e3464_))));
                                                let _e3510_ = (_e3509_ & 2139095040u);
                                                if (_e3510_ == 2139095040u) {
                                                    phi_7415_ = true;
                                                } else {
                                                    phi_7415_ = (_e3510_ == 0u);
                                                }
                                                let _e3514_ = phi_7415_;
                                                let _e3516_ = bitcast<f32>(select(_e3509_, 0u, _e3514_));
                                                let _e3517_ = bitcast<u32>((((_e204_.y * _e3440_) + (_e211_.y * _e3448_)) + ((_e218_.y * _e3456_) + (_e225_.y * _e3464_))));
                                                let _e3518_ = (_e3517_ & 2139095040u);
                                                if (_e3518_ == 2139095040u) {
                                                    phi_7431_ = true;
                                                } else {
                                                    phi_7431_ = (_e3518_ == 0u);
                                                }
                                                let _e3522_ = phi_7431_;
                                                let _e3524_ = bitcast<f32>(select(_e3517_, 0u, _e3522_));
                                                let _e3525_ = bitcast<u32>((((_e204_.z * _e3440_) + (_e211_.z * _e3448_)) + ((_e218_.z * _e3456_) + (_e225_.z * _e3464_))));
                                                let _e3526_ = (_e3525_ & 2139095040u);
                                                if (_e3526_ == 2139095040u) {
                                                    phi_7447_ = true;
                                                } else {
                                                    phi_7447_ = (_e3526_ == 0u);
                                                }
                                                let _e3530_ = phi_7447_;
                                                let _e3532_ = bitcast<f32>(select(_e3525_, 0u, _e3530_));
                                                let _e3533_ = bitcast<u32>((((_e204_.w * _e3440_) + (_e211_.w * _e3448_)) + ((_e218_.w * _e3456_) + (_e225_.w * _e3464_))));
                                                let _e3534_ = (_e3533_ & 2139095040u);
                                                if (_e3534_ == 2139095040u) {
                                                    phi_7463_ = true;
                                                } else {
                                                    phi_7463_ = (_e3534_ == 0u);
                                                }
                                                let _e3538_ = phi_7463_;
                                                let _e3540_ = bitcast<f32>(select(_e3533_, 0u, _e3538_));
                                                let _e3541_ = bitcast<u32>(_e3405_);
                                                let _e3542_ = (_e3541_ & 2139095040u);
                                                if (_e3542_ == 2139095040u) {
                                                    phi_7479_ = true;
                                                } else {
                                                    phi_7479_ = (_e3542_ == 0u);
                                                }
                                                let _e3546_ = phi_7479_;
                                                let _e3548_ = bitcast<f32>(select(_e3541_, 0u, _e3546_));
                                                let _e3549_ = bitcast<u32>(_e3414_);
                                                let _e3550_ = (_e3549_ & 2139095040u);
                                                if (_e3550_ == 2139095040u) {
                                                    phi_7495_ = true;
                                                } else {
                                                    phi_7495_ = (_e3550_ == 0u);
                                                }
                                                let _e3554_ = phi_7495_;
                                                let _e3556_ = bitcast<f32>(select(_e3549_, 0u, _e3554_));
                                                let _e3557_ = bitcast<u32>(_e3423_);
                                                let _e3558_ = (_e3557_ & 2139095040u);
                                                if (_e3558_ == 2139095040u) {
                                                    phi_7511_ = true;
                                                } else {
                                                    phi_7511_ = (_e3558_ == 0u);
                                                }
                                                let _e3562_ = phi_7511_;
                                                let _e3564_ = bitcast<f32>(select(_e3557_, 0u, _e3562_));
                                                let _e3565_ = bitcast<u32>(_e3432_);
                                                let _e3566_ = (_e3565_ & 2139095040u);
                                                if (_e3566_ == 2139095040u) {
                                                    phi_7527_ = true;
                                                } else {
                                                    phi_7527_ = (_e3566_ == 0u);
                                                }
                                                let _e3570_ = phi_7527_;
                                                let _e3572_ = bitcast<f32>(select(_e3565_, 0u, _e3570_));
                                                let _e3601_ = bitcast<u32>((((_e204_.x * _e3548_) + (_e211_.x * _e3556_)) + ((_e218_.x * _e3564_) + (_e225_.x * _e3572_))));
                                                let _e3602_ = (_e3601_ & 2139095040u);
                                                if (_e3602_ == 2139095040u) {
                                                    phi_7587_ = true;
                                                } else {
                                                    phi_7587_ = (_e3602_ == 0u);
                                                }
                                                let _e3606_ = phi_7587_;
                                                let _e3608_ = bitcast<f32>(select(_e3601_, 0u, _e3606_));
                                                let _e3609_ = bitcast<u32>((((_e204_.y * _e3548_) + (_e211_.y * _e3556_)) + ((_e218_.y * _e3564_) + (_e225_.y * _e3572_))));
                                                let _e3610_ = (_e3609_ & 2139095040u);
                                                if (_e3610_ == 2139095040u) {
                                                    phi_7603_ = true;
                                                } else {
                                                    phi_7603_ = (_e3610_ == 0u);
                                                }
                                                let _e3614_ = phi_7603_;
                                                let _e3616_ = bitcast<f32>(select(_e3609_, 0u, _e3614_));
                                                let _e3617_ = bitcast<u32>((((_e204_.z * _e3548_) + (_e211_.z * _e3556_)) + ((_e218_.z * _e3564_) + (_e225_.z * _e3572_))));
                                                let _e3618_ = (_e3617_ & 2139095040u);
                                                if (_e3618_ == 2139095040u) {
                                                    phi_7619_ = true;
                                                } else {
                                                    phi_7619_ = (_e3618_ == 0u);
                                                }
                                                let _e3622_ = phi_7619_;
                                                let _e3624_ = bitcast<f32>(select(_e3617_, 0u, _e3622_));
                                                let _e3625_ = bitcast<u32>((((_e204_.w * _e3548_) + (_e211_.w * _e3556_)) + ((_e218_.w * _e3564_) + (_e225_.w * _e3572_))));
                                                let _e3626_ = (_e3625_ & 2139095040u);
                                                if (_e3626_ == 2139095040u) {
                                                    phi_7635_ = true;
                                                } else {
                                                    phi_7635_ = (_e3626_ == 0u);
                                                }
                                                let _e3630_ = phi_7635_;
                                                let _e3632_ = bitcast<f32>(select(_e3625_, 0u, _e3630_));
                                                if (_e232_.x >= 0f) {
                                                    phi_7646_ = (_e232_.x <= 2f);
                                                } else {
                                                    phi_7646_ = false;
                                                }
                                                let _e3636_ = phi_7646_;
                                                let _e3637_ = bitcast<u32>(_e232_.x);
                                                let _e3638_ = (_e3637_ & 2139095040u);
                                                let _e3639_ = (_e3638_ == 2139095040u);
                                                if _e3639_ {
                                                    if ((_e3637_ & 2147483647u) > 2139095040u) {
                                                        phi_7712_ = 0f;
                                                    } else {
                                                        if ((_e3637_ & 2147483648u) == 0u) {
                                                            phi_7711_ = 2f;
                                                        } else {
                                                            phi_7711_ = 0f;
                                                        }
                                                        let _e3656_ = phi_7711_;
                                                        phi_7712_ = _e3656_;
                                                    }
                                                    let _e3658_ = phi_7712_;
                                                    phi_7771_ = _e3658_;
                                                } else {
                                                    if (_e232_.x < 0f) {
                                                        phi_7770_ = 0f;
                                                    } else {
                                                        if (_e232_.x > 2f) {
                                                            phi_7769_ = 2f;
                                                        } else {
                                                            if _e3639_ {
                                                                phi_7763_ = true;
                                                            } else {
                                                                phi_7763_ = (_e3638_ == 0u);
                                                            }
                                                            let _e3644_ = phi_7763_;
                                                            phi_7769_ = bitcast<f32>(select(_e3637_, 0u, _e3644_));
                                                        }
                                                        let _e3648_ = phi_7769_;
                                                        phi_7770_ = _e3648_;
                                                    }
                                                    let _e3650_ = phi_7770_;
                                                    phi_7771_ = _e3650_;
                                                }
                                                let _e3660_ = phi_7771_;
                                                let _e3665_ = ((_e3516_ + _e3608_) * 0.5f);
                                                let _e3666_ = ((_e3524_ + _e3616_) * 0.5f);
                                                let _e3667_ = ((_e3532_ + _e3624_) * 0.5f);
                                                let _e3668_ = ((_e3540_ + _e3632_) * 0.5f);
                                                if _e3636_ {
                                                    phi_7814_ = (((((_e3180_.x * (_e3665_ - _e3516_)) + (_e3180_.y * (_e3666_ - _e3524_))) + (_e3180_.z * (_e3667_ - _e3532_))) + (_e3180_.w * (_e3668_ - _e3540_))) + ((((_e3189_.x * (_e3665_ - _e3608_)) + (_e3189_.y * (_e3666_ - _e3616_))) + (_e3189_.z * (_e3667_ - _e3624_))) + (_e3189_.w * (_e3668_ - _e3632_))));
                                                } else {
                                                    phi_7814_ = 0f;
                                                }
                                                let _e3701_ = phi_7814_;
                                                let _e3702_ = (0.5f * _e3660_);
                                                let _e3703_ = (1f - _e3702_);
                                                let _e3720_ = ((_e3180_.x * _e3703_) + (_e3189_.x * _e3702_));
                                                let _e3721_ = ((_e3180_.y * _e3703_) + (_e3189_.y * _e3702_));
                                                let _e3722_ = ((_e3180_.z * _e3703_) + (_e3189_.z * _e3702_));
                                                let _e3723_ = ((_e3180_.w * _e3703_) + (_e3189_.w * _e3702_));
                                                let _e3732_ = ((_e3189_.x * _e3703_) + (_e3180_.x * _e3702_));
                                                let _e3733_ = ((_e3189_.y * _e3703_) + (_e3180_.y * _e3702_));
                                                let _e3734_ = ((_e3189_.z * _e3703_) + (_e3180_.z * _e3702_));
                                                let _e3735_ = ((_e3189_.w * _e3703_) + (_e3180_.w * _e3702_));
                                                phi_8001_ = type_22_(array<vec4<f32>, 4>(vec4<f32>(((_e3720_ * _e3372_) + (_e3732_ * _e3405_)), ((_e3721_ * _e3372_) + (_e3733_ * _e3405_)), ((_e3722_ * _e3372_) + (_e3734_ * _e3405_)), ((_e3723_ * _e3372_) + (_e3735_ * _e3405_))), vec4<f32>(((_e3720_ * _e3380_) + (_e3732_ * _e3414_)), ((_e3721_ * _e3380_) + (_e3733_ * _e3414_)), ((_e3722_ * _e3380_) + (_e3734_ * _e3414_)), ((_e3723_ * _e3380_) + (_e3735_ * _e3414_))), vec4<f32>(((_e3720_ * _e3388_) + (_e3732_ * _e3423_)), ((_e3721_ * _e3388_) + (_e3733_ * _e3423_)), ((_e3722_ * _e3388_) + (_e3734_ * _e3423_)), ((_e3723_ * _e3388_) + (_e3735_ * _e3423_))), vec4<f32>(((_e3720_ * _e3396_) + (_e3732_ * _e3432_)), ((_e3721_ * _e3396_) + (_e3733_ * _e3432_)), ((_e3722_ * _e3396_) + (_e3734_ * _e3432_)), ((_e3723_ * _e3396_) + (_e3735_ * _e3432_)))), vec4<f32>(((((_e3720_ * _e204_.x) + (_e3721_ * _e204_.y)) + (_e3722_ * _e204_.z)) + (_e3723_ * _e204_.w)), ((((_e3720_ * _e211_.x) + (_e3721_ * _e211_.y)) + (_e3722_ * _e211_.z)) + (_e3723_ * _e211_.w)), ((((_e3720_ * _e218_.x) + (_e3721_ * _e218_.y)) + (_e3722_ * _e218_.z)) + (_e3723_ * _e218_.w)), ((((_e3720_ * _e225_.x) + (_e3721_ * _e225_.y)) + (_e3722_ * _e225_.z)) + (_e3723_ * _e225_.w))), vec4<f32>(((((_e3732_ * _e204_.x) + (_e3733_ * _e204_.y)) + (_e3734_ * _e204_.z)) + (_e3735_ * _e204_.w)), ((((_e3732_ * _e211_.x) + (_e3733_ * _e211_.y)) + (_e3734_ * _e211_.z)) + (_e3735_ * _e211_.w)), ((((_e3732_ * _e218_.x) + (_e3733_ * _e218_.y)) + (_e3734_ * _e218_.z)) + (_e3735_ * _e218_.w)), ((((_e3732_ * _e225_.x) + (_e3733_ * _e225_.y)) + (_e3734_ * _e225_.z)) + (_e3735_ * _e225_.w))), _e3701_);
                                            }
                                            let _e3904_ = phi_8001_;
                                            let _e3919_ = local_16_;
                                            let _e3924_ = local_17_;
                                            let _e3929_ = local_18_;
                                            let _e3934_ = local_19_;
                                            let _e3947_ = local_20_;
                                            let _e3951_ = local_21_;
                                            let _e3955_ = local_22_;
                                            let _e3959_ = local_23_;
                                            if _e131_ {
                                                phi_8126_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8127_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8128_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                phi_8126_ = (_e3904_.member_2_ * _e190_);
                                                phi_8127_ = (_e3904_.member_2_ * _e183_);
                                                phi_8128_ = (_e3904_.member_2_ * _e197_);
                                            }
                                            let _e3999_ = phi_8126_;
                                            let _e4001_ = phi_8127_;
                                            let _e4003_ = phi_8128_;
                                            if ((_e129_ & 2u) != 0u) {
                                                let _e4006_ = ((_e297_ * _e283_) + (_e296_ * _e284_));
                                                let _e4007_ = (_e4006_ < _e97_);
                                                if _e4007_ {
                                                    if _e4007_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4010_ = upstream_adjs.member[_e4006_];
                                                    phi_8146_ = _e4010_;
                                                } else {
                                                    phi_8146_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4012_ = phi_8146_;
                                                let _e4015_ = (_e4006_ + 1u);
                                                let _e4016_ = (_e4015_ < _e97_);
                                                if _e4016_ {
                                                    if _e4016_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4019_ = upstream_adjs.member[_e4015_];
                                                    phi_8161_ = _e4019_;
                                                } else {
                                                    phi_8161_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4021_ = phi_8161_;
                                                if _e131_ {
                                                    phi_8223_ = _e3999_;
                                                    phi_8224_ = _e4001_;
                                                } else {
                                                    let _e4024_ = (_e4006_ + 2u);
                                                    let _e4025_ = (_e4024_ < _e97_);
                                                    if _e4025_ {
                                                        if _e4025_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4028_ = upstream_adjs.member[_e4024_];
                                                        phi_8179_ = _e4028_;
                                                    } else {
                                                        phi_8179_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4030_ = phi_8179_;
                                                    let _e4032_ = (_e4006_ + 3u);
                                                    let _e4033_ = (_e4032_ < _e97_);
                                                    if _e4033_ {
                                                        if _e4033_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4036_ = upstream_adjs.member[_e4032_];
                                                        phi_8207_ = _e4036_;
                                                    } else {
                                                        phi_8207_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4038_ = phi_8207_;
                                                    phi_8223_ = (_e3999_ + _e4038_);
                                                    phi_8224_ = (_e4001_ + _e4030_);
                                                }
                                                let _e4041_ = phi_8223_;
                                                let _e4043_ = phi_8224_;
                                                phi_8225_ = _e4041_;
                                                phi_8226_ = _e4043_;
                                                phi_8227_ = (vec4<f32>((_e3904_.member_1_.x * _e190_.x), (_e3904_.member_1_.y * _e190_.y), (_e3904_.member_1_.z * _e190_.z), (_e3904_.member_1_.w * _e190_.w)) + _e4021_);
                                                phi_8228_ = (vec4<f32>((_e3904_.member_1_.x * _e183_.x), (_e3904_.member_1_.y * _e183_.y), (_e3904_.member_1_.z * _e183_.z), (_e3904_.member_1_.w * _e183_.w)) + _e4012_);
                                            } else {
                                                phi_8225_ = _e3999_;
                                                phi_8226_ = _e4001_;
                                                phi_8227_ = (_e3904_.member_1_ * _e190_);
                                                phi_8228_ = (_e3904_.member_1_ * _e183_);
                                            }
                                            let _e4045_ = phi_8225_;
                                            let _e4047_ = phi_8226_;
                                            let _e4049_ = phi_8227_;
                                            let _e4051_ = phi_8228_;
                                            phi_8229_ = _e4045_;
                                            phi_8230_ = _e4047_;
                                            phi_8231_ = _e4049_;
                                            phi_8232_ = _e4051_;
                                            phi_8233_ = _e4003_;
                                            phi_8234_ = (_e3904_.member_1_ * _e197_);
                                            phi_8235_ = vec4<f32>(((_e3904_.member_1_.x * _e720_.x) + (_e3904_.member_2_.x * _e718_.x)), ((_e3904_.member_1_.y * _e720_.y) + (_e3904_.member_2_.y * _e718_.y)), ((_e3904_.member_1_.z * _e720_.z) + (_e3904_.member_2_.z * _e718_.z)), ((_e3904_.member_1_.w * _e720_.w) + (_e3904_.member_2_.w * _e718_.w)));
                                            phi_8236_ = vec4<f32>(((_e3904_.member_1_.x * _e3228_.x) + (_e3904_.member_2_.x * _e3947_.x)), ((_e3904_.member_1_.y * _e3233_.y) + (_e3904_.member_2_.y * _e3951_.y)), ((_e3904_.member_1_.z * _e3238_.z) + (_e3904_.member_2_.z * _e3955_.z)), ((_e3904_.member_1_.w * _e3243_.w) + (_e3904_.member_2_.w * _e3959_.w)));
                                            phi_8237_ = vec4<f32>(((_e3904_.member_1_.x * _e3204_.x) + (_e3904_.member_2_.x * _e3919_.x)), ((_e3904_.member_1_.y * _e3209_.y) + (_e3904_.member_2_.y * _e3924_.y)), ((_e3904_.member_1_.z * _e3214_.z) + (_e3904_.member_2_.z * _e3929_.z)), ((_e3904_.member_1_.w * _e3219_.w) + (_e3904_.member_2_.w * _e3934_.w)));
                                            phi_8238_ = _e3904_.member_3_;
                                            phi_8239_ = _e3904_.member;
                                            phi_8240_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8241_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e4101_ = phi_8229_;
                                        let _e4103_ = phi_8230_;
                                        let _e4105_ = phi_8231_;
                                        let _e4107_ = phi_8232_;
                                        let _e4109_ = phi_8233_;
                                        let _e4111_ = phi_8234_;
                                        let _e4113_ = phi_8235_;
                                        let _e4115_ = phi_8236_;
                                        let _e4117_ = phi_8237_;
                                        let _e4119_ = phi_8238_;
                                        let _e4121_ = phi_8239_;
                                        let _e4123_ = phi_8240_;
                                        let _e4125_ = phi_8241_;
                                        phi_8242_ = _e4101_;
                                        phi_8243_ = _e4103_;
                                        phi_8244_ = _e4105_;
                                        phi_8245_ = _e4107_;
                                        phi_8246_ = _e4109_;
                                        phi_8247_ = _e4111_;
                                        phi_8248_ = _e4113_;
                                        phi_8249_ = _e4115_;
                                        phi_8250_ = _e4117_;
                                        phi_8251_ = _e4119_;
                                        phi_8252_ = _e4121_;
                                        phi_8253_ = _e4123_;
                                        phi_8254_ = _e4125_;
                                    } else {
                                        phi_8242_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8243_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8244_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8245_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8246_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8247_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8248_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8249_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8250_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8251_ = 0f;
                                        phi_8252_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                        phi_8253_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e4127_ = phi_8242_;
                                    let _e4129_ = phi_8243_;
                                    let _e4131_ = phi_8244_;
                                    let _e4133_ = phi_8245_;
                                    let _e4135_ = phi_8246_;
                                    let _e4137_ = phi_8247_;
                                    let _e4139_ = phi_8248_;
                                    let _e4141_ = phi_8249_;
                                    let _e4143_ = phi_8250_;
                                    let _e4145_ = phi_8251_;
                                    let _e4147_ = phi_8252_;
                                    let _e4149_ = phi_8253_;
                                    let _e4151_ = phi_8254_;
                                    phi_19264_ = _e3172_;
                                    phi_8256_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8259_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8261_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8263_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8265_ = _e4135_;
                                    phi_8267_ = _e4137_;
                                    phi_8269_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8271_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8273_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8275_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8277_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8279_ = 0u;
                                    loop {
                                        let _e4153_ = phi_19264_;
                                        let _e4155_ = phi_8256_;
                                        let _e4157_ = phi_8259_;
                                        let _e4159_ = phi_8261_;
                                        let _e4161_ = phi_8263_;
                                        let _e4163_ = phi_8265_;
                                        let _e4165_ = phi_8267_;
                                        let _e4167_ = phi_8269_;
                                        let _e4169_ = phi_8271_;
                                        let _e4171_ = phi_8273_;
                                        let _e4173_ = phi_8275_;
                                        let _e4175_ = phi_8277_;
                                        let _e4177_ = phi_8279_;
                                        local_40_ = _e4165_;
                                        local_41_ = _e4165_;
                                        local_42_ = _e4165_;
                                        local_43_ = _e4165_;
                                        local_44_ = _e4163_;
                                        local_45_ = _e4163_;
                                        local_46_ = _e4163_;
                                        local_47_ = _e4163_;
                                        local_48_ = _e4165_;
                                        local_49_ = _e4163_;
                                        local_50_ = _e4165_;
                                        local_51_ = _e4163_;
                                        local_52_ = _e4165_;
                                        local_53_ = _e4163_;
                                        local_54_ = _e4165_;
                                        local_55_ = _e4163_;
                                        local_56_ = _e4165_;
                                        local_57_ = _e4165_;
                                        local_58_ = _e4165_;
                                        local_59_ = _e4165_;
                                        local_60_ = _e4165_;
                                        local_61_ = _e4165_;
                                        local_62_ = _e4165_;
                                        local_63_ = _e4161_;
                                        local_64_ = _e4161_;
                                        local_65_ = _e4161_;
                                        local_66_ = _e4161_;
                                        local_67_ = _e4159_;
                                        local_68_ = _e4159_;
                                        local_69_ = _e4159_;
                                        local_70_ = _e4159_;
                                        local_71_ = _e4157_;
                                        local_72_ = _e4157_;
                                        local_73_ = _e4157_;
                                        local_74_ = _e4157_;
                                        local_75_ = _e4155_;
                                        local_76_ = _e4155_;
                                        local_77_ = _e4155_;
                                        local_78_ = _e4155_;
                                        local_79_ = _e4161_;
                                        local_80_ = _e4161_;
                                        local_81_ = _e4161_;
                                        local_82_ = _e4161_;
                                        local_83_ = _e4157_;
                                        local_84_ = _e4157_;
                                        local_85_ = _e4157_;
                                        local_86_ = _e4157_;
                                        local_87_ = _e4175_;
                                        local_88_ = _e4175_;
                                        local_89_ = _e4175_;
                                        local_90_ = _e4175_;
                                        local_91_ = _e4173_;
                                        local_92_ = _e4173_;
                                        local_93_ = _e4173_;
                                        local_94_ = _e4173_;
                                        local_95_ = _e4171_;
                                        local_96_ = _e4171_;
                                        local_97_ = _e4171_;
                                        local_98_ = _e4171_;
                                        local_99_ = _e4169_;
                                        local_100_ = _e4169_;
                                        local_101_ = _e4169_;
                                        local_102_ = _e4169_;
                                        local_103_ = _e4167_;
                                        local_104_ = _e4167_;
                                        local_105_ = _e4167_;
                                        local_106_ = _e4167_;
                                        let _e4178_ = (_e4177_ < 4u);
                                        if _e4178_ {
                                            let _e4179_ = (_e4177_ & 3u);
                                            switch bitcast<i32>(_e4179_) {
                                                case 0: {
                                                    phi_8297_ = _e148_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8297_ = _e148_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8297_ = _e148_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8297_ = _e148_.w;
                                                    break;
                                                }
                                            }
                                            let _e4186_ = phi_8297_;
                                            let _e4187_ = bitcast<u32>(_e4186_);
                                            let _e4188_ = (_e4187_ & 2139095040u);
                                            let _e4189_ = (_e4188_ == 2139095040u);
                                            if _e4189_ {
                                                if ((_e4187_ & 2147483647u) > 2139095040u) {
                                                    phi_8363_ = 0.00001f;
                                                } else {
                                                    if ((_e4187_ & 2147483648u) == 0u) {
                                                        phi_8362_ = 64f;
                                                    } else {
                                                        phi_8362_ = 0.00001f;
                                                    }
                                                    let _e4206_ = phi_8362_;
                                                    phi_8363_ = _e4206_;
                                                }
                                                let _e4208_ = phi_8363_;
                                                phi_8422_ = _e4208_;
                                            } else {
                                                if (_e4186_ < 0.00001f) {
                                                    phi_8421_ = 0.00001f;
                                                } else {
                                                    if (_e4186_ > 64f) {
                                                        phi_8420_ = 64f;
                                                    } else {
                                                        if _e4189_ {
                                                            phi_8414_ = true;
                                                        } else {
                                                            phi_8414_ = (_e4188_ == 0u);
                                                        }
                                                        let _e4194_ = phi_8414_;
                                                        phi_8420_ = bitcast<f32>(select(_e4187_, 0u, _e4194_));
                                                    }
                                                    let _e4198_ = phi_8420_;
                                                    phi_8421_ = _e4198_;
                                                }
                                                let _e4200_ = phi_8421_;
                                                phi_8422_ = _e4200_;
                                            }
                                            let _e4210_ = phi_8422_;
                                            switch bitcast<i32>(_e4179_) {
                                                case 0: {
                                                    phi_8433_ = _e155_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8433_ = _e155_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8433_ = _e155_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8433_ = _e155_.w;
                                                    break;
                                                }
                                            }
                                            let _e4217_ = phi_8433_;
                                            let _e4218_ = bitcast<u32>(_e4217_);
                                            let _e4219_ = (_e4218_ & 2139095040u);
                                            let _e4220_ = (_e4219_ == 2139095040u);
                                            if _e4220_ {
                                                if ((_e4218_ & 2147483647u) > 2139095040u) {
                                                    phi_8499_ = 0f;
                                                } else {
                                                    if ((_e4218_ & 2147483648u) == 0u) {
                                                        phi_8498_ = 8f;
                                                    } else {
                                                        phi_8498_ = 0f;
                                                    }
                                                    let _e4237_ = phi_8498_;
                                                    phi_8499_ = _e4237_;
                                                }
                                                let _e4239_ = phi_8499_;
                                                phi_8558_ = _e4239_;
                                            } else {
                                                if (_e4217_ < 0f) {
                                                    phi_8557_ = 0f;
                                                } else {
                                                    if (_e4217_ > 8f) {
                                                        phi_8556_ = 8f;
                                                    } else {
                                                        if _e4220_ {
                                                            phi_8550_ = true;
                                                        } else {
                                                            phi_8550_ = (_e4219_ == 0u);
                                                        }
                                                        let _e4225_ = phi_8550_;
                                                        phi_8556_ = bitcast<f32>(select(_e4218_, 0u, _e4225_));
                                                    }
                                                    let _e4229_ = phi_8556_;
                                                    phi_8557_ = _e4229_;
                                                }
                                                let _e4231_ = phi_8557_;
                                                phi_8558_ = _e4231_;
                                            }
                                            let _e4241_ = phi_8558_;
                                            switch bitcast<i32>(_e4179_) {
                                                case 0: {
                                                    phi_8569_ = _e162_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8569_ = _e162_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8569_ = _e162_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8569_ = _e162_.w;
                                                    break;
                                                }
                                            }
                                            let _e4248_ = phi_8569_;
                                            let _e4249_ = bitcast<u32>(_e4248_);
                                            let _e4250_ = (_e4249_ & 2139095040u);
                                            let _e4251_ = (_e4250_ == 2139095040u);
                                            if _e4251_ {
                                                if ((_e4249_ & 2147483647u) > 2139095040u) {
                                                    phi_8636_ = 0f;
                                                } else {
                                                    if ((_e4249_ & 2147483648u) == 0u) {
                                                        phi_8635_ = 5f;
                                                    } else {
                                                        phi_8635_ = -5f;
                                                    }
                                                    let _e4268_ = phi_8635_;
                                                    phi_8636_ = _e4268_;
                                                }
                                                let _e4270_ = phi_8636_;
                                                phi_8695_ = _e4270_;
                                            } else {
                                                if (_e4248_ < -5f) {
                                                    phi_8694_ = -5f;
                                                } else {
                                                    if (_e4248_ > 5f) {
                                                        phi_8693_ = 5f;
                                                    } else {
                                                        if _e4251_ {
                                                            phi_8687_ = true;
                                                        } else {
                                                            phi_8687_ = (_e4250_ == 0u);
                                                        }
                                                        let _e4256_ = phi_8687_;
                                                        phi_8693_ = bitcast<f32>(select(_e4249_, 0u, _e4256_));
                                                    }
                                                    let _e4260_ = phi_8693_;
                                                    phi_8694_ = _e4260_;
                                                }
                                                let _e4262_ = phi_8694_;
                                                phi_8695_ = _e4262_;
                                            }
                                            let _e4272_ = phi_8695_;
                                            switch bitcast<i32>(_e4179_) {
                                                case 0: {
                                                    phi_8706_ = _e169_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8706_ = _e169_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8706_ = _e169_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8706_ = _e169_.w;
                                                    break;
                                                }
                                            }
                                            let _e4279_ = phi_8706_;
                                            let _e4280_ = bitcast<u32>(_e4279_);
                                            let _e4281_ = (_e4280_ & 2139095040u);
                                            let _e4282_ = (_e4281_ == 2139095040u);
                                            if _e4282_ {
                                                if ((_e4280_ & 2147483647u) > 2139095040u) {
                                                    phi_8773_ = 0f;
                                                } else {
                                                    if ((_e4280_ & 2147483648u) == 0u) {
                                                        phi_8772_ = 5f;
                                                    } else {
                                                        phi_8772_ = -5f;
                                                    }
                                                    let _e4299_ = phi_8772_;
                                                    phi_8773_ = _e4299_;
                                                }
                                                let _e4301_ = phi_8773_;
                                                phi_8832_ = _e4301_;
                                            } else {
                                                if (_e4279_ < -5f) {
                                                    phi_8831_ = -5f;
                                                } else {
                                                    if (_e4279_ > 5f) {
                                                        phi_8830_ = 5f;
                                                    } else {
                                                        if _e4282_ {
                                                            phi_8824_ = true;
                                                        } else {
                                                            phi_8824_ = (_e4281_ == 0u);
                                                        }
                                                        let _e4287_ = phi_8824_;
                                                        phi_8830_ = bitcast<f32>(select(_e4280_, 0u, _e4287_));
                                                    }
                                                    let _e4291_ = phi_8830_;
                                                    phi_8831_ = _e4291_;
                                                }
                                                let _e4293_ = phi_8831_;
                                                phi_8832_ = _e4293_;
                                            }
                                            let _e4303_ = phi_8832_;
                                            switch bitcast<i32>(_e4179_) {
                                                case 0: {
                                                    phi_8843_ = _e176_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8843_ = _e176_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8843_ = _e176_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8843_ = _e176_.w;
                                                    break;
                                                }
                                            }
                                            let _e4310_ = phi_8843_;
                                            let _e4311_ = bitcast<u32>(_e4310_);
                                            let _e4312_ = (_e4311_ & 2139095040u);
                                            let _e4313_ = (_e4312_ == 2139095040u);
                                            if _e4313_ {
                                                if ((_e4311_ & 2147483647u) > 2139095040u) {
                                                    phi_8909_ = 0f;
                                                } else {
                                                    if ((_e4311_ & 2147483648u) == 0u) {
                                                        phi_8908_ = 16f;
                                                    } else {
                                                        phi_8908_ = 0f;
                                                    }
                                                    let _e4330_ = phi_8908_;
                                                    phi_8909_ = _e4330_;
                                                }
                                                let _e4332_ = phi_8909_;
                                                phi_8968_ = _e4332_;
                                            } else {
                                                if (_e4310_ < 0f) {
                                                    phi_8967_ = 0f;
                                                } else {
                                                    if (_e4310_ > 16f) {
                                                        phi_8966_ = 16f;
                                                    } else {
                                                        if _e4313_ {
                                                            phi_8960_ = true;
                                                        } else {
                                                            phi_8960_ = (_e4312_ == 0u);
                                                        }
                                                        let _e4318_ = phi_8960_;
                                                        phi_8966_ = bitcast<f32>(select(_e4311_, 0u, _e4318_));
                                                    }
                                                    let _e4322_ = phi_8966_;
                                                    phi_8967_ = _e4322_;
                                                }
                                                let _e4324_ = phi_8967_;
                                                phi_8968_ = _e4324_;
                                            }
                                            let _e4334_ = phi_8968_;
                                            if _e279_ {
                                                switch bitcast<i32>(_e4179_) {
                                                    case 0: {
                                                        phi_8982_ = _e797_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_8982_ = _e797_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_8982_ = _e797_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_8982_ = _e797_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4341_ = phi_8982_;
                                                phi_8983_ = _e4341_;
                                            } else {
                                                phi_8983_ = 0f;
                                            }
                                            let _e4343_ = phi_8983_;
                                            if _e279_ {
                                                switch bitcast<i32>(_e4179_) {
                                                    case 0: {
                                                        phi_8997_ = _e795_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_8997_ = _e795_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_8997_ = _e795_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_8997_ = _e795_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4350_ = phi_8997_;
                                                phi_8998_ = _e4350_;
                                            } else {
                                                phi_8998_ = 0f;
                                            }
                                            let _e4352_ = phi_8998_;
                                            let _e4353_ = bitcast<u32>(_e4343_);
                                            let _e4354_ = (_e4353_ & 2139095040u);
                                            let _e4355_ = (_e4354_ == 2139095040u);
                                            if _e4355_ {
                                                if ((_e4353_ & 2147483647u) > 2139095040u) {
                                                    phi_9065_ = 0f;
                                                } else {
                                                    if ((_e4353_ & 2147483648u) == 0u) {
                                                        phi_9064_ = 64f;
                                                    } else {
                                                        phi_9064_ = -64f;
                                                    }
                                                    let _e4372_ = phi_9064_;
                                                    phi_9065_ = _e4372_;
                                                }
                                                let _e4374_ = phi_9065_;
                                                phi_9124_ = _e4374_;
                                            } else {
                                                if (_e4343_ < -64f) {
                                                    phi_9123_ = -64f;
                                                } else {
                                                    if (_e4343_ > 64f) {
                                                        phi_9122_ = 64f;
                                                    } else {
                                                        if _e4355_ {
                                                            phi_9116_ = true;
                                                        } else {
                                                            phi_9116_ = (_e4354_ == 0u);
                                                        }
                                                        let _e4360_ = phi_9116_;
                                                        phi_9122_ = bitcast<f32>(select(_e4353_, 0u, _e4360_));
                                                    }
                                                    let _e4364_ = phi_9122_;
                                                    phi_9123_ = _e4364_;
                                                }
                                                let _e4366_ = phi_9123_;
                                                phi_9124_ = _e4366_;
                                            }
                                            let _e4376_ = phi_9124_;
                                            let _e4377_ = bitcast<u32>(_e4352_);
                                            let _e4378_ = (_e4377_ & 2139095040u);
                                            let _e4379_ = (_e4378_ == 2139095040u);
                                            if _e4379_ {
                                                if ((_e4377_ & 2147483647u) > 2139095040u) {
                                                    phi_9191_ = 0f;
                                                } else {
                                                    if ((_e4377_ & 2147483648u) == 0u) {
                                                        phi_9190_ = 64f;
                                                    } else {
                                                        phi_9190_ = -64f;
                                                    }
                                                    let _e4396_ = phi_9190_;
                                                    phi_9191_ = _e4396_;
                                                }
                                                let _e4398_ = phi_9191_;
                                                phi_9250_ = _e4398_;
                                            } else {
                                                if (_e4352_ < -64f) {
                                                    phi_9249_ = -64f;
                                                } else {
                                                    if (_e4352_ > 64f) {
                                                        phi_9248_ = 64f;
                                                    } else {
                                                        if _e4379_ {
                                                            phi_9242_ = true;
                                                        } else {
                                                            phi_9242_ = (_e4378_ == 0u);
                                                        }
                                                        let _e4384_ = phi_9242_;
                                                        phi_9248_ = bitcast<f32>(select(_e4377_, 0u, _e4384_));
                                                    }
                                                    let _e4388_ = phi_9248_;
                                                    phi_9249_ = _e4388_;
                                                }
                                                let _e4390_ = phi_9249_;
                                                phi_9250_ = _e4390_;
                                            }
                                            let _e4400_ = phi_9250_;
                                            let _e4403_ = ((_e4272_ * _e4376_) + (_e4303_ * _e4400_));
                                            let _e4404_ = (_e4403_ >= -5f);
                                            if _e4404_ {
                                                phi_9259_ = (_e4403_ <= 5f);
                                            } else {
                                                phi_9259_ = false;
                                            }
                                            let _e4407_ = phi_9259_;
                                            let _e4408_ = select(-5f, _e4403_, _e4404_);
                                            let _e4410_ = select(5f, _e4408_, (_e4408_ <= 5f));
                                            let _e4412_ = bitcast<u32>((_e4410_ + 12582912f));
                                            let _e4416_ = (_e4410_ - f32((bitcast<i32>(_e4412_) - 1262485504i)));
                                            let _e4431_ = (bitcast<f32>(((_e4412_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e4416_)) * _e4416_)) * _e4416_)) * _e4416_)) * _e4416_)));
                                            let _e4432_ = (_e4210_ * _e4431_);
                                            if (_e4432_ >= 0.00001f) {
                                                phi_9296_ = (_e4432_ <= 64f);
                                            } else {
                                                phi_9296_ = false;
                                            }
                                            let _e4436_ = phi_9296_;
                                            let _e4437_ = bitcast<u32>(_e4432_);
                                            let _e4438_ = (_e4437_ & 2139095040u);
                                            let _e4439_ = (_e4438_ == 2139095040u);
                                            if _e4439_ {
                                                if ((_e4437_ & 2147483647u) > 2139095040u) {
                                                    phi_9362_ = 0.00001f;
                                                } else {
                                                    if ((_e4437_ & 2147483648u) == 0u) {
                                                        phi_9361_ = 64f;
                                                    } else {
                                                        phi_9361_ = 0.00001f;
                                                    }
                                                    let _e4456_ = phi_9361_;
                                                    phi_9362_ = _e4456_;
                                                }
                                                let _e4458_ = phi_9362_;
                                                phi_9421_ = _e4458_;
                                            } else {
                                                if (_e4432_ < 0.00001f) {
                                                    phi_9420_ = 0.00001f;
                                                } else {
                                                    if (_e4432_ > 64f) {
                                                        phi_9419_ = 64f;
                                                    } else {
                                                        if _e4439_ {
                                                            phi_9413_ = true;
                                                        } else {
                                                            phi_9413_ = (_e4438_ == 0u);
                                                        }
                                                        let _e4444_ = phi_9413_;
                                                        phi_9419_ = bitcast<f32>(select(_e4437_, 0u, _e4444_));
                                                    }
                                                    let _e4448_ = phi_9419_;
                                                    phi_9420_ = _e4448_;
                                                }
                                                let _e4450_ = phi_9420_;
                                                phi_9421_ = _e4450_;
                                            }
                                            let _e4460_ = phi_9421_;
                                            let _e4461_ = (_e4376_ > 0f);
                                            let _e4462_ = select(0f, _e4376_, _e4461_);
                                            let _e4464_ = (_e4241_ + (_e4334_ * _e4462_));
                                            if (_e4464_ >= 0f) {
                                                phi_9434_ = (_e4464_ <= 64f);
                                            } else {
                                                phi_9434_ = false;
                                            }
                                            let _e4468_ = phi_9434_;
                                            let _e4469_ = bitcast<u32>(_e4464_);
                                            let _e4470_ = (_e4469_ & 2139095040u);
                                            let _e4471_ = (_e4470_ == 2139095040u);
                                            if _e4471_ {
                                                if ((_e4469_ & 2147483647u) > 2139095040u) {
                                                    phi_9500_ = 0f;
                                                } else {
                                                    if ((_e4469_ & 2147483648u) == 0u) {
                                                        phi_9499_ = 64f;
                                                    } else {
                                                        phi_9499_ = 0f;
                                                    }
                                                    let _e4488_ = phi_9499_;
                                                    phi_9500_ = _e4488_;
                                                }
                                                let _e4490_ = phi_9500_;
                                                phi_9559_ = _e4490_;
                                            } else {
                                                if (_e4464_ < 0f) {
                                                    phi_9558_ = 0f;
                                                } else {
                                                    if (_e4464_ > 64f) {
                                                        phi_9557_ = 64f;
                                                    } else {
                                                        if _e4471_ {
                                                            phi_9551_ = true;
                                                        } else {
                                                            phi_9551_ = (_e4470_ == 0u);
                                                        }
                                                        let _e4476_ = phi_9551_;
                                                        phi_9557_ = bitcast<f32>(select(_e4469_, 0u, _e4476_));
                                                    }
                                                    let _e4480_ = phi_9557_;
                                                    phi_9558_ = _e4480_;
                                                }
                                                let _e4482_ = phi_9558_;
                                                phi_9559_ = _e4482_;
                                            }
                                            let _e4492_ = phi_9559_;
                                            let _e4495_ = (1f + (_e4460_ * (_e4460_ + _e4492_)));
                                            let _e4498_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4495_)));
                                            let _e4502_ = (_e4498_ + (_e4498_ * (1f - (_e4495_ * _e4498_))));
                                            let _e4506_ = (_e4502_ + (_e4502_ * (1f - (_e4495_ * _e4502_))));
                                            let _e4507_ = (_e4460_ * _e4506_);
                                            let _e4508_ = (_e4460_ * _e4507_);
                                            if _e288_ {
                                                switch bitcast<i32>(_e4179_) {
                                                    case 0: {
                                                        phi_9589_ = _e4133_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9589_ = _e4133_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9589_ = _e4133_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9589_ = _e4133_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4515_ = phi_9589_;
                                                switch bitcast<i32>(_e4179_) {
                                                    case 0: {
                                                        phi_9600_ = _e4131_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9600_ = _e4131_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9600_ = _e4131_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9600_ = _e4131_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4522_ = phi_9600_;
                                                switch bitcast<i32>(_e4179_) {
                                                    case 0: {
                                                        phi_9611_ = _e4151_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9611_ = _e4151_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9611_ = _e4151_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9611_ = _e4151_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4529_ = phi_9611_;
                                                let _e4530_ = (_e4507_ + _e4507_);
                                                let _e4533_ = (_e4522_ - (_e4492_ * _e4529_));
                                                let _e4534_ = (_e4515_ - _e4529_);
                                                phi_9630_ = type_19_(((_e4506_ + _e4506_) - 1f), _e4530_, -(_e4530_), (1f - (_e4508_ + _e4508_)), ((_e4506_ * _e4533_) + (_e4507_ * _e4534_)), (_e4534_ - ((_e4507_ * _e4533_) + (_e4508_ * _e4534_))));
                                            } else {
                                                phi_9630_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4548_ = phi_9630_;
                                            let _e4553_ = ((_e126_ * 8u) + (((_e125_ * _e119_) + _e140_) * 16u));
                                            let _e4555_ = (_e4553_ + (_e4177_ * 2u));
                                            let _e4556_ = (_e134_ == 0u);
                                            if _e4556_ {
                                                phi_9661_ = array<f32, 2>(0f, 0f);
                                            } else {
                                                let _e4557_ = (_e4555_ + 1u);
                                                let _e4558_ = (_e4557_ < _e103_);
                                                if _e4558_ {
                                                    if _e4558_ {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e4561_ = tile_adj_boundaries.member[_e4557_];
                                                    phi_9657_ = _e4561_;
                                                } else {
                                                    phi_9657_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4563_ = phi_9657_;
                                                phi_9661_ = array<f32, 2>(_e4563_.z, _e4563_.w);
                                            }
                                            let _e4568_ = phi_9661_;
                                            let _e4569_ = (_e105_ & 255u);
                                            let _e4571_ = (_e4569_ >> bitcast<u32>(1i));
                                            let _e4573_ = ((_e4569_ & 1u) != 0u);
                                            if _e4573_ {
                                                let _e4574_ = (_e4571_ & 127u);
                                                if (_e4574_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4574_] = _e4548_.member;
                                                let _e4579_ = (128u + _e4574_);
                                                if (_e4579_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4579_] = _e4548_.member_1_;
                                                let _e4583_ = (256u + _e4574_);
                                                if (_e4583_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4583_] = _e4548_.member_2_;
                                                let _e4587_ = (384u + _e4574_);
                                                if (_e4587_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4587_] = _e4548_.member_3_;
                                                let _e4591_ = (512u + _e4574_);
                                                if (_e4591_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4591_] = _e4548_.member_4_;
                                                let _e4595_ = (640u + _e4574_);
                                                if (_e4595_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4595_] = _e4548_.member_5_;
                                            }
                                            workgroupBarrier();
                                            if _e4573_ {
                                                phi_9806_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                phi_9807_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                            } else {
                                                let _e4598_ = (_e4571_ & 127u);
                                                if (_e4598_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4601_ = scan_scratch[_e4598_];
                                                let _e4602_ = (128u + _e4598_);
                                                if (_e4602_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4605_ = scan_scratch[_e4602_];
                                                let _e4606_ = (256u + _e4598_);
                                                if (_e4606_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4609_ = scan_scratch[_e4606_];
                                                let _e4610_ = (384u + _e4598_);
                                                if (_e4610_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4613_ = scan_scratch[_e4610_];
                                                let _e4614_ = (512u + _e4598_);
                                                if (_e4614_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4617_ = scan_scratch[_e4614_];
                                                let _e4618_ = (640u + _e4598_);
                                                if (_e4618_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4621_ = scan_scratch[_e4618_];
                                                phi_9806_ = type_19_(((_e4548_.member * _e4601_) + (_e4548_.member_1_ * _e4609_)), ((_e4548_.member * _e4605_) + (_e4548_.member_1_ * _e4613_)), ((_e4548_.member_2_ * _e4601_) + (_e4548_.member_3_ * _e4609_)), ((_e4548_.member_2_ * _e4605_) + (_e4548_.member_3_ * _e4613_)), (((_e4548_.member * _e4617_) + (_e4548_.member_1_ * _e4621_)) + _e4548_.member_4_), (((_e4548_.member_2_ * _e4617_) + (_e4548_.member_3_ * _e4621_)) + _e4548_.member_5_));
                                                phi_9807_ = type_19_(_e4601_, _e4605_, _e4609_, _e4613_, _e4617_, _e4621_);
                                            }
                                            let _e4651_ = phi_9806_;
                                            let _e4653_ = phi_9807_;
                                            workgroupBarrier();
                                            if _e4573_ {
                                            } else {
                                                let _e4654_ = (_e4571_ & 127u);
                                                if (_e4654_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4654_] = _e4651_.member;
                                                let _e4659_ = (128u + _e4654_);
                                                if (_e4659_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4659_] = _e4651_.member_1_;
                                                let _e4663_ = (256u + _e4654_);
                                                if (_e4663_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4663_] = _e4651_.member_2_;
                                                let _e4667_ = (384u + _e4654_);
                                                if (_e4667_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4667_] = _e4651_.member_3_;
                                                let _e4671_ = (512u + _e4654_);
                                                if (_e4671_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4671_] = _e4651_.member_4_;
                                                let _e4675_ = (640u + _e4654_);
                                                if (_e4675_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4675_] = _e4651_.member_5_;
                                            }
                                            workgroupBarrier();
                                            let _e4678_ = (_e4569_ < 128u);
                                            if _e4678_ {
                                                let _e4679_ = (_e4569_ & 127u);
                                                if (_e4679_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4682_ = scan_scratch[_e4679_];
                                                let _e4683_ = (128u + _e4679_);
                                                if (_e4683_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4686_ = scan_scratch[_e4683_];
                                                let _e4687_ = (256u + _e4679_);
                                                if (_e4687_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4690_ = scan_scratch[_e4687_];
                                                let _e4691_ = (384u + _e4679_);
                                                if (_e4691_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4694_ = scan_scratch[_e4691_];
                                                let _e4695_ = (512u + _e4679_);
                                                if (_e4695_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4698_ = scan_scratch[_e4695_];
                                                let _e4699_ = (640u + _e4679_);
                                                if (_e4699_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4702_ = scan_scratch[_e4699_];
                                                phi_9913_ = type_19_(_e4682_, _e4686_, _e4690_, _e4694_, _e4698_, _e4702_);
                                            } else {
                                                phi_9913_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4705_ = phi_9913_;
                                            phi_9915_ = 1u;
                                            phi_9918_ = _e4705_;
                                            loop {
                                                let _e4707_ = phi_9915_;
                                                let _e4709_ = phi_9918_;
                                                let _e4710_ = (_e4707_ < 128u);
                                                if _e4710_ {
                                                    if _e4678_ {
                                                        let _e4711_ = (_e4569_ + _e4707_);
                                                        let _e4712_ = (_e4711_ < 128u);
                                                        if _e4712_ {
                                                            let _e4713_ = (_e4711_ & 127u);
                                                            if (_e4713_ < 1024u) {
                                                            } else {
                                                                phi_19197_ = true;
                                                                break;
                                                            }
                                                            let _e4716_ = scan_scratch[_e4713_];
                                                            let _e4717_ = (128u + _e4713_);
                                                            if (_e4717_ < 1024u) {
                                                            } else {
                                                                phi_19197_ = true;
                                                                break;
                                                            }
                                                            let _e4720_ = scan_scratch[_e4717_];
                                                            let _e4721_ = (256u + _e4713_);
                                                            if (_e4721_ < 1024u) {
                                                            } else {
                                                                phi_19197_ = true;
                                                                break;
                                                            }
                                                            let _e4724_ = scan_scratch[_e4721_];
                                                            let _e4725_ = (384u + _e4713_);
                                                            if (_e4725_ < 1024u) {
                                                            } else {
                                                                phi_19197_ = true;
                                                                break;
                                                            }
                                                            let _e4728_ = scan_scratch[_e4725_];
                                                            let _e4729_ = (512u + _e4713_);
                                                            if (_e4729_ < 1024u) {
                                                            } else {
                                                                phi_19197_ = true;
                                                                break;
                                                            }
                                                            let _e4732_ = scan_scratch[_e4729_];
                                                            let _e4733_ = (640u + _e4713_);
                                                            if (_e4733_ < 1024u) {
                                                            } else {
                                                                phi_19197_ = true;
                                                                break;
                                                            }
                                                            let _e4736_ = scan_scratch[_e4733_];
                                                            phi_10019_ = type_19_(((_e4709_.member * _e4716_) + (_e4709_.member_1_ * _e4724_)), ((_e4709_.member * _e4720_) + (_e4709_.member_1_ * _e4728_)), ((_e4709_.member_2_ * _e4716_) + (_e4709_.member_3_ * _e4724_)), ((_e4709_.member_2_ * _e4720_) + (_e4709_.member_3_ * _e4728_)), (((_e4709_.member * _e4732_) + (_e4709_.member_1_ * _e4736_)) + _e4709_.member_4_), (((_e4709_.member_2_ * _e4732_) + (_e4709_.member_3_ * _e4736_)) + _e4709_.member_5_));
                                                        } else {
                                                            phi_10019_ = type_19_();
                                                        }
                                                        let _e4765_ = phi_10019_;
                                                        phi_10021_ = _e4765_;
                                                        phi_10022_ = select(true, false, _e4712_);
                                                    } else {
                                                        phi_10021_ = type_19_();
                                                        phi_10022_ = true;
                                                    }
                                                    let _e4768_ = phi_10021_;
                                                    let _e4770_ = phi_10022_;
                                                    if _e4770_ {
                                                        phi_10026_ = _e4709_;
                                                    } else {
                                                        phi_10026_ = _e4768_;
                                                    }
                                                    let _e4772_ = phi_10026_;
                                                    workgroupBarrier();
                                                    if _e4678_ {
                                                        let _e4773_ = (_e4569_ & 127u);
                                                        if (_e4773_ < 1024u) {
                                                        } else {
                                                            phi_19197_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4773_] = _e4772_.member;
                                                        let _e4778_ = (128u + _e4773_);
                                                        if (_e4778_ < 1024u) {
                                                        } else {
                                                            phi_19197_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4778_] = _e4772_.member_1_;
                                                        let _e4782_ = (256u + _e4773_);
                                                        if (_e4782_ < 1024u) {
                                                        } else {
                                                            phi_19197_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4782_] = _e4772_.member_2_;
                                                        let _e4786_ = (384u + _e4773_);
                                                        if (_e4786_ < 1024u) {
                                                        } else {
                                                            phi_19197_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4786_] = _e4772_.member_3_;
                                                        let _e4790_ = (512u + _e4773_);
                                                        if (_e4790_ < 1024u) {
                                                        } else {
                                                            phi_19197_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4790_] = _e4772_.member_4_;
                                                        let _e4794_ = (640u + _e4773_);
                                                        if (_e4794_ < 1024u) {
                                                        } else {
                                                            phi_19197_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4794_] = _e4772_.member_5_;
                                                        phi_10079_ = _e4772_;
                                                    } else {
                                                        phi_10079_ = _e4709_;
                                                    }
                                                    let _e4798_ = phi_10079_;
                                                    workgroupBarrier();
                                                    phi_9916_ = (_e4707_ << bitcast<u32>(1i));
                                                    phi_9919_ = _e4798_;
                                                } else {
                                                    phi_9916_ = u32();
                                                    phi_9919_ = type_19_();
                                                }
                                                let _e4802_ = phi_9916_;
                                                let _e4804_ = phi_9919_;
                                                phi_9915_ = _e4802_;
                                                phi_9918_ = _e4804_;
                                                phi_19197_ = _e4153_;
                                                if !(_e4710_) {
                                                    break;
                                                }
                                            }
                                            let _e4807_ = phi_19197_;
                                            phi_19608_ = _e4807_;
                                            if _e4807_ {
                                                break;
                                            }
                                            let _e4808_ = (_e4571_ + 1u);
                                            let _e4809_ = (_e4808_ < 128u);
                                            if _e4809_ {
                                                let _e4810_ = (_e4808_ & 127u);
                                                if (_e4810_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4813_ = scan_scratch[_e4810_];
                                                let _e4814_ = (128u + _e4810_);
                                                if (_e4814_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4817_ = scan_scratch[_e4814_];
                                                let _e4818_ = (256u + _e4810_);
                                                if (_e4818_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4821_ = scan_scratch[_e4818_];
                                                let _e4822_ = (384u + _e4810_);
                                                if (_e4822_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4825_ = scan_scratch[_e4822_];
                                                let _e4826_ = (512u + _e4810_);
                                                if (_e4826_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4829_ = scan_scratch[_e4826_];
                                                let _e4830_ = (640u + _e4810_);
                                                if (_e4830_ < 1024u) {
                                                } else {
                                                    phi_19608_ = true;
                                                    break;
                                                }
                                                let _e4833_ = scan_scratch[_e4830_];
                                                phi_10137_ = type_19_(_e4813_, _e4817_, _e4821_, _e4825_, _e4829_, _e4833_);
                                            } else {
                                                phi_10137_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4836_ = phi_10137_;
                                            if _e4573_ {
                                                phi_10188_ = _e4836_;
                                            } else {
                                                phi_10188_ = type_19_(((_e4653_.member * _e4836_.member) + (_e4653_.member_1_ * _e4836_.member_2_)), ((_e4653_.member * _e4836_.member_1_) + (_e4653_.member_1_ * _e4836_.member_3_)), ((_e4653_.member_2_ * _e4836_.member) + (_e4653_.member_3_ * _e4836_.member_2_)), ((_e4653_.member_2_ * _e4836_.member_1_) + (_e4653_.member_3_ * _e4836_.member_3_)), (((_e4653_.member * _e4836_.member_4_) + (_e4653_.member_1_ * _e4836_.member_5_)) + _e4653_.member_4_), (((_e4653_.member_2_ * _e4836_.member_4_) + (_e4653_.member_3_ * _e4836_.member_5_)) + _e4653_.member_5_));
                                            }
                                            let _e4871_ = phi_10188_;
                                            let _e4873_ = scan_scratch[0];
                                            let _e4875_ = scan_scratch[128];
                                            let _e4877_ = scan_scratch[256];
                                            let _e4879_ = scan_scratch[384];
                                            let _e4881_ = scan_scratch[512];
                                            let _e4883_ = scan_scratch[640];
                                            workgroupBarrier();
                                            if _e4556_ {
                                                if (_e105_ == 0u) {
                                                    let _e5275_ = (_e4555_ < _e103_);
                                                    if _e5275_ {
                                                        if _e5275_ {
                                                        } else {
                                                            phi_19608_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e4555_] = vec4<f32>(_e4873_, _e4875_, _e4877_, _e4879_);
                                                    }
                                                    let _e5278_ = (_e4555_ + 1u);
                                                    let _e5280_ = (_e5278_ < _e103_);
                                                    if _e5280_ {
                                                        if _e5280_ {
                                                        } else {
                                                            phi_19608_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e5278_] = vec4<f32>(_e4881_, _e4883_, 0f, 0f);
                                                    }
                                                }
                                                phi_10579_ = _e4157_;
                                                phi_10580_ = _e4161_;
                                                phi_10581_ = _e4165_;
                                                phi_10582_ = _e4167_;
                                                phi_10583_ = _e4169_;
                                                phi_10584_ = _e4171_;
                                                phi_10585_ = _e4173_;
                                                phi_10586_ = _e4175_;
                                            } else {
                                                if _e288_ {
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10299_ = _e720_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10299_ = _e720_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10299_ = _e720_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10299_ = _e720_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4906_ = phi_10299_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            let _e4915_ = local_26_;
                                                            phi_10310_ = _e4915_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4912_ = local_25_;
                                                            phi_10310_ = _e4912_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4909_ = local_24_;
                                                            phi_10310_ = _e4909_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4918_ = local_27_;
                                                            phi_10310_ = _e4918_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4921_ = phi_10310_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            let _e4930_ = local_30_;
                                                            phi_10321_ = _e4930_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4927_ = local_29_;
                                                            phi_10321_ = _e4927_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4924_ = local_28_;
                                                            phi_10321_ = _e4924_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4933_ = local_31_;
                                                            phi_10321_ = _e4933_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4936_ = phi_10321_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10332_ = _e4133_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10332_ = _e4133_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10332_ = _e4133_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10332_ = _e4133_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4943_ = phi_10332_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10343_ = _e4131_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10343_ = _e4131_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10343_ = _e4131_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10343_ = _e4131_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4950_ = phi_10343_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10354_ = _e4151_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10354_ = _e4151_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10354_ = _e4151_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10354_ = _e4151_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4957_ = phi_10354_;
                                                    let _e4958_ = (_e4906_ - _e4936_);
                                                    let _e4965_ = ((_e4950_ - (_e4492_ * _e4957_)) + (2f * (((_e4871_.member * _e4568_[0]) + (_e4871_.member_1_ * _e4568_[1])) + _e4871_.member_4_)));
                                                    let _e4968_ = ((_e4943_ - _e4957_) + (2f * (((_e4871_.member_2_ * _e4568_[0]) + (_e4871_.member_3_ * _e4568_[1])) + _e4871_.member_5_)));
                                                    let _e4972_ = (_e4957_ + ((_e4507_ * _e4965_) + (_e4508_ * _e4968_)));
                                                    let _e4977_ = (_e4958_ * _e4968_);
                                                    let _e4979_ = (((_e4958_ * _e4965_) + (_e4921_ * _e4968_)) + (_e4460_ * _e4977_));
                                                    let _e4981_ = ((_e4921_ * _e4965_) + (_e4460_ * _e4979_));
                                                    let _e4983_ = -((_e4506_ * _e4506_));
                                                    let _e4997_ = select(0f, (((_e4507_ * _e4977_) + (_e4506_ * _e4979_)) + ((_e4983_ * ((2f * _e4460_) + _e4492_)) * _e4981_)), _e4436_);
                                                    let _e4998_ = (_e4997_ * _e4431_);
                                                    let _e4999_ = select(0f, ((-(((_e4506_ * _e4921_) + (_e4507_ * _e4958_))) * _e4957_) + ((_e4983_ * _e4460_) * _e4981_)), _e4468_);
                                                    if _e279_ {
                                                        if _e4407_ {
                                                            phi_10412_ = ((_e4997_ * _e4432_) * 0.6931472f);
                                                        } else {
                                                            phi_10412_ = 0f;
                                                        }
                                                        let _e5004_ = phi_10412_;
                                                        if _e4461_ {
                                                            phi_10417_ = (_e4999_ * _e4334_);
                                                        } else {
                                                            phi_10417_ = 0f;
                                                        }
                                                        let _e5007_ = phi_10417_;
                                                        phi_10426_ = type_23_(_e4972_, ((_e5004_ * _e4272_) + _e5007_), (_e5004_ * _e4303_), _e4998_, _e4999_, (_e5004_ * _e4376_), (_e5004_ * _e4400_), (_e4999_ * _e4462_));
                                                    } else {
                                                        phi_10426_ = type_23_(_e4972_, 0f, 0f, _e4998_, _e4999_, 0f, 0f, 0f);
                                                    }
                                                    let _e5016_ = phi_10426_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10446_ = vec4<f32>((_e4165_.x + _e5016_.member), _e4165_.y, _e4165_.z, _e4165_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10446_ = vec4<f32>(_e4165_.x, (_e4165_.y + _e5016_.member), _e4165_.z, _e4165_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10446_ = vec4<f32>(_e4165_.x, _e4165_.y, (_e4165_.z + _e5016_.member), _e4165_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10446_ = vec4<f32>(_e4165_.x, _e4165_.y, _e4165_.z, (_e4165_.w + _e5016_.member));
                                                            break;
                                                        }
                                                    }
                                                    let _e5048_ = phi_10446_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10458_ = vec4<f32>(_e5016_.member_1_, _e4161_.y, _e4161_.z, _e4161_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10458_ = vec4<f32>(_e4161_.x, _e5016_.member_1_, _e4161_.z, _e4161_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10458_ = vec4<f32>(_e4161_.x, _e4161_.y, _e5016_.member_1_, _e4161_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10458_ = vec4<f32>(_e4161_.x, _e4161_.y, _e4161_.z, _e5016_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5072_ = phi_10458_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10470_ = vec4<f32>(_e5016_.member_2_, _e4157_.y, _e4157_.z, _e4157_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10470_ = vec4<f32>(_e4157_.x, _e5016_.member_2_, _e4157_.z, _e4157_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10470_ = vec4<f32>(_e4157_.x, _e4157_.y, _e5016_.member_2_, _e4157_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10470_ = vec4<f32>(_e4157_.x, _e4157_.y, _e4157_.z, _e5016_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5096_ = phi_10470_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10490_ = vec4<f32>((_e4175_.x + _e5016_.member_3_), _e4175_.y, _e4175_.z, _e4175_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10490_ = vec4<f32>(_e4175_.x, (_e4175_.y + _e5016_.member_3_), _e4175_.z, _e4175_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10490_ = vec4<f32>(_e4175_.x, _e4175_.y, (_e4175_.z + _e5016_.member_3_), _e4175_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10490_ = vec4<f32>(_e4175_.x, _e4175_.y, _e4175_.z, (_e4175_.w + _e5016_.member_3_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5128_ = phi_10490_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10510_ = vec4<f32>((_e4173_.x + _e5016_.member_4_), _e4173_.y, _e4173_.z, _e4173_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10510_ = vec4<f32>(_e4173_.x, (_e4173_.y + _e5016_.member_4_), _e4173_.z, _e4173_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10510_ = vec4<f32>(_e4173_.x, _e4173_.y, (_e4173_.z + _e5016_.member_4_), _e4173_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10510_ = vec4<f32>(_e4173_.x, _e4173_.y, _e4173_.z, (_e4173_.w + _e5016_.member_4_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5160_ = phi_10510_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10530_ = vec4<f32>((_e4171_.x + _e5016_.member_5_), _e4171_.y, _e4171_.z, _e4171_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10530_ = vec4<f32>(_e4171_.x, (_e4171_.y + _e5016_.member_5_), _e4171_.z, _e4171_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10530_ = vec4<f32>(_e4171_.x, _e4171_.y, (_e4171_.z + _e5016_.member_5_), _e4171_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10530_ = vec4<f32>(_e4171_.x, _e4171_.y, _e4171_.z, (_e4171_.w + _e5016_.member_5_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5192_ = phi_10530_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10550_ = vec4<f32>((_e4169_.x + _e5016_.member_6_), _e4169_.y, _e4169_.z, _e4169_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10550_ = vec4<f32>(_e4169_.x, (_e4169_.y + _e5016_.member_6_), _e4169_.z, _e4169_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10550_ = vec4<f32>(_e4169_.x, _e4169_.y, (_e4169_.z + _e5016_.member_6_), _e4169_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10550_ = vec4<f32>(_e4169_.x, _e4169_.y, _e4169_.z, (_e4169_.w + _e5016_.member_6_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5224_ = phi_10550_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10570_ = vec4<f32>((_e4167_.x + _e5016_.member_7_), _e4167_.y, _e4167_.z, _e4167_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10570_ = vec4<f32>(_e4167_.x, (_e4167_.y + _e5016_.member_7_), _e4167_.z, _e4167_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10570_ = vec4<f32>(_e4167_.x, _e4167_.y, (_e4167_.z + _e5016_.member_7_), _e4167_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10570_ = vec4<f32>(_e4167_.x, _e4167_.y, _e4167_.z, (_e4167_.w + _e5016_.member_7_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5256_ = phi_10570_;
                                                    phi_10571_ = _e5096_;
                                                    phi_10572_ = _e5072_;
                                                    phi_10573_ = _e5048_;
                                                    phi_10574_ = _e5256_;
                                                    phi_10575_ = _e5224_;
                                                    phi_10576_ = _e5192_;
                                                    phi_10577_ = _e5160_;
                                                    phi_10578_ = _e5128_;
                                                } else {
                                                    phi_10571_ = _e4157_;
                                                    phi_10572_ = _e4161_;
                                                    phi_10573_ = _e4165_;
                                                    phi_10574_ = _e4167_;
                                                    phi_10575_ = _e4169_;
                                                    phi_10576_ = _e4171_;
                                                    phi_10577_ = _e4173_;
                                                    phi_10578_ = _e4175_;
                                                }
                                                let _e5258_ = phi_10571_;
                                                let _e5260_ = phi_10572_;
                                                let _e5262_ = phi_10573_;
                                                let _e5264_ = phi_10574_;
                                                let _e5266_ = phi_10575_;
                                                let _e5268_ = phi_10576_;
                                                let _e5270_ = phi_10577_;
                                                let _e5272_ = phi_10578_;
                                                phi_10579_ = _e5258_;
                                                phi_10580_ = _e5260_;
                                                phi_10581_ = _e5262_;
                                                phi_10582_ = _e5264_;
                                                phi_10583_ = _e5266_;
                                                phi_10584_ = _e5268_;
                                                phi_10585_ = _e5270_;
                                                phi_10586_ = _e5272_;
                                            }
                                            let _e5284_ = phi_10579_;
                                            let _e5286_ = phi_10580_;
                                            let _e5288_ = phi_10581_;
                                            let _e5290_ = phi_10582_;
                                            let _e5292_ = phi_10583_;
                                            let _e5294_ = phi_10584_;
                                            let _e5296_ = phi_10585_;
                                            let _e5298_ = phi_10586_;
                                            if _e131_ {
                                                phi_19610_ = _e4807_;
                                                phi_12208_ = _e4155_;
                                                phi_12209_ = _e4159_;
                                                phi_12210_ = _e4163_;
                                                phi_12211_ = _e5290_;
                                                phi_12212_ = _e5292_;
                                                phi_12213_ = _e5294_;
                                                phi_12214_ = _e5296_;
                                                phi_12215_ = _e5298_;
                                            } else {
                                                if _e279_ {
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10603_ = _e796_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10603_ = _e796_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10603_ = _e796_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10603_ = _e796_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5305_ = phi_10603_;
                                                    phi_10604_ = _e5305_;
                                                } else {
                                                    phi_10604_ = 0f;
                                                }
                                                let _e5307_ = phi_10604_;
                                                if _e279_ {
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_10618_ = _e794_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10618_ = _e794_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10618_ = _e794_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10618_ = _e794_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5314_ = phi_10618_;
                                                    phi_10619_ = _e5314_;
                                                } else {
                                                    phi_10619_ = 0f;
                                                }
                                                let _e5316_ = phi_10619_;
                                                let _e5317_ = bitcast<u32>(_e5307_);
                                                let _e5318_ = (_e5317_ & 2139095040u);
                                                let _e5319_ = (_e5318_ == 2139095040u);
                                                if _e5319_ {
                                                    if ((_e5317_ & 2147483647u) > 2139095040u) {
                                                        phi_10686_ = 0f;
                                                    } else {
                                                        if ((_e5317_ & 2147483648u) == 0u) {
                                                            phi_10685_ = 64f;
                                                        } else {
                                                            phi_10685_ = -64f;
                                                        }
                                                        let _e5336_ = phi_10685_;
                                                        phi_10686_ = _e5336_;
                                                    }
                                                    let _e5338_ = phi_10686_;
                                                    phi_10745_ = _e5338_;
                                                } else {
                                                    if (_e5307_ < -64f) {
                                                        phi_10744_ = -64f;
                                                    } else {
                                                        if (_e5307_ > 64f) {
                                                            phi_10743_ = 64f;
                                                        } else {
                                                            if _e5319_ {
                                                                phi_10737_ = true;
                                                            } else {
                                                                phi_10737_ = (_e5318_ == 0u);
                                                            }
                                                            let _e5324_ = phi_10737_;
                                                            phi_10743_ = bitcast<f32>(select(_e5317_, 0u, _e5324_));
                                                        }
                                                        let _e5328_ = phi_10743_;
                                                        phi_10744_ = _e5328_;
                                                    }
                                                    let _e5330_ = phi_10744_;
                                                    phi_10745_ = _e5330_;
                                                }
                                                let _e5340_ = phi_10745_;
                                                let _e5341_ = bitcast<u32>(_e5316_);
                                                let _e5342_ = (_e5341_ & 2139095040u);
                                                let _e5343_ = (_e5342_ == 2139095040u);
                                                if _e5343_ {
                                                    if ((_e5341_ & 2147483647u) > 2139095040u) {
                                                        phi_10812_ = 0f;
                                                    } else {
                                                        if ((_e5341_ & 2147483648u) == 0u) {
                                                            phi_10811_ = 64f;
                                                        } else {
                                                            phi_10811_ = -64f;
                                                        }
                                                        let _e5360_ = phi_10811_;
                                                        phi_10812_ = _e5360_;
                                                    }
                                                    let _e5362_ = phi_10812_;
                                                    phi_10871_ = _e5362_;
                                                } else {
                                                    if (_e5316_ < -64f) {
                                                        phi_10870_ = -64f;
                                                    } else {
                                                        if (_e5316_ > 64f) {
                                                            phi_10869_ = 64f;
                                                        } else {
                                                            if _e5343_ {
                                                                phi_10863_ = true;
                                                            } else {
                                                                phi_10863_ = (_e5342_ == 0u);
                                                            }
                                                            let _e5348_ = phi_10863_;
                                                            phi_10869_ = bitcast<f32>(select(_e5341_, 0u, _e5348_));
                                                        }
                                                        let _e5352_ = phi_10869_;
                                                        phi_10870_ = _e5352_;
                                                    }
                                                    let _e5354_ = phi_10870_;
                                                    phi_10871_ = _e5354_;
                                                }
                                                let _e5364_ = phi_10871_;
                                                let _e5367_ = ((_e4272_ * _e5340_) + (_e4303_ * _e5364_));
                                                let _e5368_ = (_e5367_ >= -5f);
                                                if _e5368_ {
                                                    phi_10880_ = (_e5367_ <= 5f);
                                                } else {
                                                    phi_10880_ = false;
                                                }
                                                let _e5371_ = phi_10880_;
                                                let _e5372_ = select(-5f, _e5367_, _e5368_);
                                                let _e5374_ = select(5f, _e5372_, (_e5372_ <= 5f));
                                                let _e5376_ = bitcast<u32>((_e5374_ + 12582912f));
                                                let _e5380_ = (_e5374_ - f32((bitcast<i32>(_e5376_) - 1262485504i)));
                                                let _e5395_ = (bitcast<f32>(((_e5376_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e5380_)) * _e5380_)) * _e5380_)) * _e5380_)) * _e5380_)));
                                                let _e5396_ = (_e4210_ * _e5395_);
                                                if (_e5396_ >= 0.00001f) {
                                                    phi_10917_ = (_e5396_ <= 64f);
                                                } else {
                                                    phi_10917_ = false;
                                                }
                                                let _e5400_ = phi_10917_;
                                                let _e5401_ = bitcast<u32>(_e5396_);
                                                let _e5402_ = (_e5401_ & 2139095040u);
                                                let _e5403_ = (_e5402_ == 2139095040u);
                                                if _e5403_ {
                                                    if ((_e5401_ & 2147483647u) > 2139095040u) {
                                                        phi_10983_ = 0.00001f;
                                                    } else {
                                                        if ((_e5401_ & 2147483648u) == 0u) {
                                                            phi_10982_ = 64f;
                                                        } else {
                                                            phi_10982_ = 0.00001f;
                                                        }
                                                        let _e5420_ = phi_10982_;
                                                        phi_10983_ = _e5420_;
                                                    }
                                                    let _e5422_ = phi_10983_;
                                                    phi_11042_ = _e5422_;
                                                } else {
                                                    if (_e5396_ < 0.00001f) {
                                                        phi_11041_ = 0.00001f;
                                                    } else {
                                                        if (_e5396_ > 64f) {
                                                            phi_11040_ = 64f;
                                                        } else {
                                                            if _e5403_ {
                                                                phi_11034_ = true;
                                                            } else {
                                                                phi_11034_ = (_e5402_ == 0u);
                                                            }
                                                            let _e5408_ = phi_11034_;
                                                            phi_11040_ = bitcast<f32>(select(_e5401_, 0u, _e5408_));
                                                        }
                                                        let _e5412_ = phi_11040_;
                                                        phi_11041_ = _e5412_;
                                                    }
                                                    let _e5414_ = phi_11041_;
                                                    phi_11042_ = _e5414_;
                                                }
                                                let _e5424_ = phi_11042_;
                                                let _e5425_ = (_e5340_ > 0f);
                                                let _e5426_ = select(0f, _e5340_, _e5425_);
                                                let _e5428_ = (_e4241_ + (_e4334_ * _e5426_));
                                                if (_e5428_ >= 0f) {
                                                    phi_11055_ = (_e5428_ <= 64f);
                                                } else {
                                                    phi_11055_ = false;
                                                }
                                                let _e5432_ = phi_11055_;
                                                let _e5433_ = bitcast<u32>(_e5428_);
                                                let _e5434_ = (_e5433_ & 2139095040u);
                                                let _e5435_ = (_e5434_ == 2139095040u);
                                                if _e5435_ {
                                                    if ((_e5433_ & 2147483647u) > 2139095040u) {
                                                        phi_11121_ = 0f;
                                                    } else {
                                                        if ((_e5433_ & 2147483648u) == 0u) {
                                                            phi_11120_ = 64f;
                                                        } else {
                                                            phi_11120_ = 0f;
                                                        }
                                                        let _e5452_ = phi_11120_;
                                                        phi_11121_ = _e5452_;
                                                    }
                                                    let _e5454_ = phi_11121_;
                                                    phi_11180_ = _e5454_;
                                                } else {
                                                    if (_e5428_ < 0f) {
                                                        phi_11179_ = 0f;
                                                    } else {
                                                        if (_e5428_ > 64f) {
                                                            phi_11178_ = 64f;
                                                        } else {
                                                            if _e5435_ {
                                                                phi_11172_ = true;
                                                            } else {
                                                                phi_11172_ = (_e5434_ == 0u);
                                                            }
                                                            let _e5440_ = phi_11172_;
                                                            phi_11178_ = bitcast<f32>(select(_e5433_, 0u, _e5440_));
                                                        }
                                                        let _e5444_ = phi_11178_;
                                                        phi_11179_ = _e5444_;
                                                    }
                                                    let _e5446_ = phi_11179_;
                                                    phi_11180_ = _e5446_;
                                                }
                                                let _e5456_ = phi_11180_;
                                                let _e5459_ = (1f + (_e5424_ * (_e5424_ + _e5456_)));
                                                let _e5462_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5459_)));
                                                let _e5466_ = (_e5462_ + (_e5462_ * (1f - (_e5459_ * _e5462_))));
                                                let _e5470_ = (_e5466_ + (_e5466_ * (1f - (_e5459_ * _e5466_))));
                                                let _e5471_ = (_e5424_ * _e5470_);
                                                let _e5472_ = (_e5424_ * _e5471_);
                                                if _e288_ {
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_11210_ = _e4129_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11210_ = _e4129_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11210_ = _e4129_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11210_ = _e4129_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5479_ = phi_11210_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_11221_ = _e4127_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11221_ = _e4127_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11221_ = _e4127_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11221_ = _e4127_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5486_ = phi_11221_;
                                                    switch bitcast<i32>(_e4179_) {
                                                        case 0: {
                                                            phi_11232_ = _e4149_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11232_ = _e4149_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11232_ = _e4149_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11232_ = _e4149_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5493_ = phi_11232_;
                                                    let _e5494_ = (_e5471_ + _e5471_);
                                                    let _e5497_ = (_e5486_ - (_e5456_ * _e5493_));
                                                    let _e5498_ = (_e5479_ - _e5493_);
                                                    phi_11251_ = type_19_(((_e5470_ + _e5470_) - 1f), _e5494_, -(_e5494_), (1f - (_e5472_ + _e5472_)), ((_e5470_ * _e5497_) + (_e5471_ * _e5498_)), (_e5498_ - ((_e5471_ * _e5497_) + (_e5472_ * _e5498_))));
                                                } else {
                                                    phi_11251_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5512_ = phi_11251_;
                                                let _e5515_ = (_e4553_ + ((4u + _e4177_) * 2u));
                                                if _e4556_ {
                                                    phi_11282_ = array<f32, 2>(0f, 0f);
                                                } else {
                                                    let _e5516_ = (_e5515_ + 1u);
                                                    let _e5517_ = (_e5516_ < _e103_);
                                                    if _e5517_ {
                                                        if _e5517_ {
                                                        } else {
                                                            phi_19608_ = true;
                                                            break;
                                                        }
                                                        let _e5520_ = tile_adj_boundaries.member[_e5516_];
                                                        phi_11278_ = _e5520_;
                                                    } else {
                                                        phi_11278_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e5522_ = phi_11278_;
                                                    phi_11282_ = array<f32, 2>(_e5522_.z, _e5522_.w);
                                                }
                                                let _e5527_ = phi_11282_;
                                                if _e4573_ {
                                                    let _e5528_ = (_e4571_ & 127u);
                                                    if (_e5528_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5528_] = _e5512_.member;
                                                    let _e5533_ = (128u + _e5528_);
                                                    if (_e5533_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5533_] = _e5512_.member_1_;
                                                    let _e5537_ = (256u + _e5528_);
                                                    if (_e5537_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5537_] = _e5512_.member_2_;
                                                    let _e5541_ = (384u + _e5528_);
                                                    if (_e5541_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5541_] = _e5512_.member_3_;
                                                    let _e5545_ = (512u + _e5528_);
                                                    if (_e5545_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5545_] = _e5512_.member_4_;
                                                    let _e5549_ = (640u + _e5528_);
                                                    if (_e5549_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5549_] = _e5512_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4573_ {
                                                    phi_11427_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_11428_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e5552_ = (_e4571_ & 127u);
                                                    if (_e5552_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5555_ = scan_scratch[_e5552_];
                                                    let _e5556_ = (128u + _e5552_);
                                                    if (_e5556_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5559_ = scan_scratch[_e5556_];
                                                    let _e5560_ = (256u + _e5552_);
                                                    if (_e5560_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5563_ = scan_scratch[_e5560_];
                                                    let _e5564_ = (384u + _e5552_);
                                                    if (_e5564_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5567_ = scan_scratch[_e5564_];
                                                    let _e5568_ = (512u + _e5552_);
                                                    if (_e5568_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5571_ = scan_scratch[_e5568_];
                                                    let _e5572_ = (640u + _e5552_);
                                                    if (_e5572_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5575_ = scan_scratch[_e5572_];
                                                    phi_11427_ = type_19_(((_e5512_.member * _e5555_) + (_e5512_.member_1_ * _e5563_)), ((_e5512_.member * _e5559_) + (_e5512_.member_1_ * _e5567_)), ((_e5512_.member_2_ * _e5555_) + (_e5512_.member_3_ * _e5563_)), ((_e5512_.member_2_ * _e5559_) + (_e5512_.member_3_ * _e5567_)), (((_e5512_.member * _e5571_) + (_e5512_.member_1_ * _e5575_)) + _e5512_.member_4_), (((_e5512_.member_2_ * _e5571_) + (_e5512_.member_3_ * _e5575_)) + _e5512_.member_5_));
                                                    phi_11428_ = type_19_(_e5555_, _e5559_, _e5563_, _e5567_, _e5571_, _e5575_);
                                                }
                                                let _e5605_ = phi_11427_;
                                                let _e5607_ = phi_11428_;
                                                workgroupBarrier();
                                                if _e4573_ {
                                                } else {
                                                    let _e5608_ = (_e4571_ & 127u);
                                                    if (_e5608_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5608_] = _e5605_.member;
                                                    let _e5613_ = (128u + _e5608_);
                                                    if (_e5613_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5613_] = _e5605_.member_1_;
                                                    let _e5617_ = (256u + _e5608_);
                                                    if (_e5617_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5617_] = _e5605_.member_2_;
                                                    let _e5621_ = (384u + _e5608_);
                                                    if (_e5621_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5621_] = _e5605_.member_3_;
                                                    let _e5625_ = (512u + _e5608_);
                                                    if (_e5625_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5625_] = _e5605_.member_4_;
                                                    let _e5629_ = (640u + _e5608_);
                                                    if (_e5629_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5629_] = _e5605_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4678_ {
                                                    let _e5632_ = (_e4569_ & 127u);
                                                    if (_e5632_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5635_ = scan_scratch[_e5632_];
                                                    let _e5636_ = (128u + _e5632_);
                                                    if (_e5636_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5639_ = scan_scratch[_e5636_];
                                                    let _e5640_ = (256u + _e5632_);
                                                    if (_e5640_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5643_ = scan_scratch[_e5640_];
                                                    let _e5644_ = (384u + _e5632_);
                                                    if (_e5644_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5647_ = scan_scratch[_e5644_];
                                                    let _e5648_ = (512u + _e5632_);
                                                    if (_e5648_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5651_ = scan_scratch[_e5648_];
                                                    let _e5652_ = (640u + _e5632_);
                                                    if (_e5652_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5655_ = scan_scratch[_e5652_];
                                                    phi_11534_ = type_19_(_e5635_, _e5639_, _e5643_, _e5647_, _e5651_, _e5655_);
                                                } else {
                                                    phi_11534_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5658_ = phi_11534_;
                                                phi_11536_ = 1u;
                                                phi_11539_ = _e5658_;
                                                loop {
                                                    let _e5660_ = phi_11536_;
                                                    let _e5662_ = phi_11539_;
                                                    let _e5663_ = (_e5660_ < 128u);
                                                    if _e5663_ {
                                                        if _e4678_ {
                                                            let _e5664_ = (_e4569_ + _e5660_);
                                                            let _e5665_ = (_e5664_ < 128u);
                                                            if _e5665_ {
                                                                let _e5666_ = (_e5664_ & 127u);
                                                                if (_e5666_ < 1024u) {
                                                                } else {
                                                                    phi_19487_ = true;
                                                                    break;
                                                                }
                                                                let _e5669_ = scan_scratch[_e5666_];
                                                                let _e5670_ = (128u + _e5666_);
                                                                if (_e5670_ < 1024u) {
                                                                } else {
                                                                    phi_19487_ = true;
                                                                    break;
                                                                }
                                                                let _e5673_ = scan_scratch[_e5670_];
                                                                let _e5674_ = (256u + _e5666_);
                                                                if (_e5674_ < 1024u) {
                                                                } else {
                                                                    phi_19487_ = true;
                                                                    break;
                                                                }
                                                                let _e5677_ = scan_scratch[_e5674_];
                                                                let _e5678_ = (384u + _e5666_);
                                                                if (_e5678_ < 1024u) {
                                                                } else {
                                                                    phi_19487_ = true;
                                                                    break;
                                                                }
                                                                let _e5681_ = scan_scratch[_e5678_];
                                                                let _e5682_ = (512u + _e5666_);
                                                                if (_e5682_ < 1024u) {
                                                                } else {
                                                                    phi_19487_ = true;
                                                                    break;
                                                                }
                                                                let _e5685_ = scan_scratch[_e5682_];
                                                                let _e5686_ = (640u + _e5666_);
                                                                if (_e5686_ < 1024u) {
                                                                } else {
                                                                    phi_19487_ = true;
                                                                    break;
                                                                }
                                                                let _e5689_ = scan_scratch[_e5686_];
                                                                phi_11640_ = type_19_(((_e5662_.member * _e5669_) + (_e5662_.member_1_ * _e5677_)), ((_e5662_.member * _e5673_) + (_e5662_.member_1_ * _e5681_)), ((_e5662_.member_2_ * _e5669_) + (_e5662_.member_3_ * _e5677_)), ((_e5662_.member_2_ * _e5673_) + (_e5662_.member_3_ * _e5681_)), (((_e5662_.member * _e5685_) + (_e5662_.member_1_ * _e5689_)) + _e5662_.member_4_), (((_e5662_.member_2_ * _e5685_) + (_e5662_.member_3_ * _e5689_)) + _e5662_.member_5_));
                                                            } else {
                                                                phi_11640_ = type_19_();
                                                            }
                                                            let _e5718_ = phi_11640_;
                                                            phi_11642_ = _e5718_;
                                                            phi_11643_ = select(true, false, _e5665_);
                                                        } else {
                                                            phi_11642_ = type_19_();
                                                            phi_11643_ = true;
                                                        }
                                                        let _e5721_ = phi_11642_;
                                                        let _e5723_ = phi_11643_;
                                                        if _e5723_ {
                                                            phi_11647_ = _e5662_;
                                                        } else {
                                                            phi_11647_ = _e5721_;
                                                        }
                                                        let _e5725_ = phi_11647_;
                                                        workgroupBarrier();
                                                        if _e4678_ {
                                                            let _e5726_ = (_e4569_ & 127u);
                                                            if (_e5726_ < 1024u) {
                                                            } else {
                                                                phi_19487_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5726_] = _e5725_.member;
                                                            let _e5731_ = (128u + _e5726_);
                                                            if (_e5731_ < 1024u) {
                                                            } else {
                                                                phi_19487_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5731_] = _e5725_.member_1_;
                                                            let _e5735_ = (256u + _e5726_);
                                                            if (_e5735_ < 1024u) {
                                                            } else {
                                                                phi_19487_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5735_] = _e5725_.member_2_;
                                                            let _e5739_ = (384u + _e5726_);
                                                            if (_e5739_ < 1024u) {
                                                            } else {
                                                                phi_19487_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5739_] = _e5725_.member_3_;
                                                            let _e5743_ = (512u + _e5726_);
                                                            if (_e5743_ < 1024u) {
                                                            } else {
                                                                phi_19487_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5743_] = _e5725_.member_4_;
                                                            let _e5747_ = (640u + _e5726_);
                                                            if (_e5747_ < 1024u) {
                                                            } else {
                                                                phi_19487_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5747_] = _e5725_.member_5_;
                                                            phi_11700_ = _e5725_;
                                                        } else {
                                                            phi_11700_ = _e5662_;
                                                        }
                                                        let _e5751_ = phi_11700_;
                                                        workgroupBarrier();
                                                        phi_11537_ = (_e5660_ << bitcast<u32>(1i));
                                                        phi_11540_ = _e5751_;
                                                    } else {
                                                        phi_11537_ = u32();
                                                        phi_11540_ = type_19_();
                                                    }
                                                    let _e5755_ = phi_11537_;
                                                    let _e5757_ = phi_11540_;
                                                    phi_11536_ = _e5755_;
                                                    phi_11539_ = _e5757_;
                                                    phi_19487_ = _e4807_;
                                                    if !(_e5663_) {
                                                        break;
                                                    }
                                                }
                                                let _e5760_ = phi_19487_;
                                                phi_19608_ = _e5760_;
                                                if _e5760_ {
                                                    break;
                                                }
                                                if _e4809_ {
                                                    let _e5761_ = (_e4808_ & 127u);
                                                    if (_e5761_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5764_ = scan_scratch[_e5761_];
                                                    let _e5765_ = (128u + _e5761_);
                                                    if (_e5765_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5768_ = scan_scratch[_e5765_];
                                                    let _e5769_ = (256u + _e5761_);
                                                    if (_e5769_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5772_ = scan_scratch[_e5769_];
                                                    let _e5773_ = (384u + _e5761_);
                                                    if (_e5773_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5776_ = scan_scratch[_e5773_];
                                                    let _e5777_ = (512u + _e5761_);
                                                    if (_e5777_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5780_ = scan_scratch[_e5777_];
                                                    let _e5781_ = (640u + _e5761_);
                                                    if (_e5781_ < 1024u) {
                                                    } else {
                                                        phi_19608_ = true;
                                                        break;
                                                    }
                                                    let _e5784_ = scan_scratch[_e5781_];
                                                    phi_11758_ = type_19_(_e5764_, _e5768_, _e5772_, _e5776_, _e5780_, _e5784_);
                                                } else {
                                                    phi_11758_ = type_19_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5787_ = phi_11758_;
                                                if _e4573_ {
                                                    phi_11809_ = _e5787_;
                                                } else {
                                                    phi_11809_ = type_19_(((_e5607_.member * _e5787_.member) + (_e5607_.member_1_ * _e5787_.member_2_)), ((_e5607_.member * _e5787_.member_1_) + (_e5607_.member_1_ * _e5787_.member_3_)), ((_e5607_.member_2_ * _e5787_.member) + (_e5607_.member_3_ * _e5787_.member_2_)), ((_e5607_.member_2_ * _e5787_.member_1_) + (_e5607_.member_3_ * _e5787_.member_3_)), (((_e5607_.member * _e5787_.member_4_) + (_e5607_.member_1_ * _e5787_.member_5_)) + _e5607_.member_4_), (((_e5607_.member_2_ * _e5787_.member_4_) + (_e5607_.member_3_ * _e5787_.member_5_)) + _e5607_.member_5_));
                                                }
                                                let _e5822_ = phi_11809_;
                                                let _e5823_ = scan_scratch[0];
                                                let _e5824_ = scan_scratch[128];
                                                let _e5825_ = scan_scratch[256];
                                                let _e5826_ = scan_scratch[384];
                                                let _e5827_ = scan_scratch[512];
                                                let _e5828_ = scan_scratch[640];
                                                workgroupBarrier();
                                                if _e4556_ {
                                                    if (_e105_ == 0u) {
                                                        let _e6220_ = (_e5515_ < _e103_);
                                                        if _e6220_ {
                                                            if _e6220_ {
                                                            } else {
                                                                phi_19608_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e5515_] = vec4<f32>(_e5823_, _e5824_, _e5825_, _e5826_);
                                                        }
                                                        let _e6223_ = (_e5515_ + 1u);
                                                        let _e6225_ = (_e6223_ < _e103_);
                                                        if _e6225_ {
                                                            if _e6225_ {
                                                            } else {
                                                                phi_19608_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e6223_] = vec4<f32>(_e5827_, _e5828_, 0f, 0f);
                                                        }
                                                    }
                                                    phi_12200_ = _e4155_;
                                                    phi_12201_ = _e4159_;
                                                    phi_12202_ = _e4163_;
                                                    phi_12203_ = _e5290_;
                                                    phi_12204_ = _e5292_;
                                                    phi_12205_ = _e5294_;
                                                    phi_12206_ = _e5296_;
                                                    phi_12207_ = _e5298_;
                                                } else {
                                                    if _e288_ {
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_11920_ = _e718_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11920_ = _e718_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11920_ = _e718_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11920_ = _e718_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5851_ = phi_11920_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                let _e5860_ = local_34_;
                                                                phi_11931_ = _e5860_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5857_ = local_33_;
                                                                phi_11931_ = _e5857_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5854_ = local_32_;
                                                                phi_11931_ = _e5854_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5863_ = local_35_;
                                                                phi_11931_ = _e5863_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5866_ = phi_11931_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                let _e5875_ = local_38_;
                                                                phi_11942_ = _e5875_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5872_ = local_37_;
                                                                phi_11942_ = _e5872_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5869_ = local_36_;
                                                                phi_11942_ = _e5869_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5878_ = local_39_;
                                                                phi_11942_ = _e5878_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5881_ = phi_11942_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_11953_ = _e4129_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11953_ = _e4129_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11953_ = _e4129_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11953_ = _e4129_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5888_ = phi_11953_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_11964_ = _e4127_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11964_ = _e4127_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11964_ = _e4127_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11964_ = _e4127_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5895_ = phi_11964_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_11975_ = _e4149_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11975_ = _e4149_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11975_ = _e4149_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11975_ = _e4149_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5902_ = phi_11975_;
                                                        let _e5903_ = (_e5851_ - _e5881_);
                                                        let _e5910_ = ((_e5895_ - (_e5456_ * _e5902_)) + (2f * (((_e5822_.member * _e5527_[0]) + (_e5822_.member_1_ * _e5527_[1])) + _e5822_.member_4_)));
                                                        let _e5913_ = ((_e5888_ - _e5902_) + (2f * (((_e5822_.member_2_ * _e5527_[0]) + (_e5822_.member_3_ * _e5527_[1])) + _e5822_.member_5_)));
                                                        let _e5917_ = (_e5902_ + ((_e5471_ * _e5910_) + (_e5472_ * _e5913_)));
                                                        let _e5922_ = (_e5903_ * _e5913_);
                                                        let _e5924_ = (((_e5903_ * _e5910_) + (_e5866_ * _e5913_)) + (_e5424_ * _e5922_));
                                                        let _e5926_ = ((_e5866_ * _e5910_) + (_e5424_ * _e5924_));
                                                        let _e5928_ = -((_e5470_ * _e5470_));
                                                        let _e5942_ = select(0f, (((_e5471_ * _e5922_) + (_e5470_ * _e5924_)) + ((_e5928_ * ((2f * _e5424_) + _e5456_)) * _e5926_)), _e5400_);
                                                        let _e5943_ = (_e5942_ * _e5395_);
                                                        let _e5944_ = select(0f, ((-(((_e5470_ * _e5866_) + (_e5471_ * _e5903_))) * _e5902_) + ((_e5928_ * _e5424_) * _e5926_)), _e5432_);
                                                        if _e279_ {
                                                            if _e5371_ {
                                                                phi_12033_ = ((_e5942_ * _e5396_) * 0.6931472f);
                                                            } else {
                                                                phi_12033_ = 0f;
                                                            }
                                                            let _e5949_ = phi_12033_;
                                                            if _e5425_ {
                                                                phi_12038_ = (_e5944_ * _e4334_);
                                                            } else {
                                                                phi_12038_ = 0f;
                                                            }
                                                            let _e5952_ = phi_12038_;
                                                            phi_12047_ = type_23_(_e5917_, ((_e5949_ * _e4272_) + _e5952_), (_e5949_ * _e4303_), _e5943_, _e5944_, (_e5949_ * _e5340_), (_e5949_ * _e5364_), (_e5944_ * _e5426_));
                                                        } else {
                                                            phi_12047_ = type_23_(_e5917_, 0f, 0f, _e5943_, _e5944_, 0f, 0f, 0f);
                                                        }
                                                        let _e5961_ = phi_12047_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12067_ = vec4<f32>((_e4163_.x + _e5961_.member), _e4163_.y, _e4163_.z, _e4163_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12067_ = vec4<f32>(_e4163_.x, (_e4163_.y + _e5961_.member), _e4163_.z, _e4163_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12067_ = vec4<f32>(_e4163_.x, _e4163_.y, (_e4163_.z + _e5961_.member), _e4163_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12067_ = vec4<f32>(_e4163_.x, _e4163_.y, _e4163_.z, (_e4163_.w + _e5961_.member));
                                                                break;
                                                            }
                                                        }
                                                        let _e5993_ = phi_12067_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12079_ = vec4<f32>(_e5961_.member_1_, _e4159_.y, _e4159_.z, _e4159_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12079_ = vec4<f32>(_e4159_.x, _e5961_.member_1_, _e4159_.z, _e4159_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12079_ = vec4<f32>(_e4159_.x, _e4159_.y, _e5961_.member_1_, _e4159_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12079_ = vec4<f32>(_e4159_.x, _e4159_.y, _e4159_.z, _e5961_.member_1_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6017_ = phi_12079_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12091_ = vec4<f32>(_e5961_.member_2_, _e4155_.y, _e4155_.z, _e4155_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12091_ = vec4<f32>(_e4155_.x, _e5961_.member_2_, _e4155_.z, _e4155_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12091_ = vec4<f32>(_e4155_.x, _e4155_.y, _e5961_.member_2_, _e4155_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12091_ = vec4<f32>(_e4155_.x, _e4155_.y, _e4155_.z, _e5961_.member_2_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6041_ = phi_12091_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12111_ = vec4<f32>((_e5298_.x + _e5961_.member_3_), _e5298_.y, _e5298_.z, _e5298_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12111_ = vec4<f32>(_e5298_.x, (_e5298_.y + _e5961_.member_3_), _e5298_.z, _e5298_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12111_ = vec4<f32>(_e5298_.x, _e5298_.y, (_e5298_.z + _e5961_.member_3_), _e5298_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12111_ = vec4<f32>(_e5298_.x, _e5298_.y, _e5298_.z, (_e5298_.w + _e5961_.member_3_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6073_ = phi_12111_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12131_ = vec4<f32>((_e5296_.x + _e5961_.member_4_), _e5296_.y, _e5296_.z, _e5296_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12131_ = vec4<f32>(_e5296_.x, (_e5296_.y + _e5961_.member_4_), _e5296_.z, _e5296_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12131_ = vec4<f32>(_e5296_.x, _e5296_.y, (_e5296_.z + _e5961_.member_4_), _e5296_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12131_ = vec4<f32>(_e5296_.x, _e5296_.y, _e5296_.z, (_e5296_.w + _e5961_.member_4_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6105_ = phi_12131_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12151_ = vec4<f32>((_e5294_.x + _e5961_.member_5_), _e5294_.y, _e5294_.z, _e5294_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12151_ = vec4<f32>(_e5294_.x, (_e5294_.y + _e5961_.member_5_), _e5294_.z, _e5294_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12151_ = vec4<f32>(_e5294_.x, _e5294_.y, (_e5294_.z + _e5961_.member_5_), _e5294_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12151_ = vec4<f32>(_e5294_.x, _e5294_.y, _e5294_.z, (_e5294_.w + _e5961_.member_5_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6137_ = phi_12151_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12171_ = vec4<f32>((_e5292_.x + _e5961_.member_6_), _e5292_.y, _e5292_.z, _e5292_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12171_ = vec4<f32>(_e5292_.x, (_e5292_.y + _e5961_.member_6_), _e5292_.z, _e5292_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12171_ = vec4<f32>(_e5292_.x, _e5292_.y, (_e5292_.z + _e5961_.member_6_), _e5292_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12171_ = vec4<f32>(_e5292_.x, _e5292_.y, _e5292_.z, (_e5292_.w + _e5961_.member_6_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6169_ = phi_12171_;
                                                        switch bitcast<i32>(_e4179_) {
                                                            case 0: {
                                                                phi_12191_ = vec4<f32>((_e5290_.x + _e5961_.member_7_), _e5290_.y, _e5290_.z, _e5290_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12191_ = vec4<f32>(_e5290_.x, (_e5290_.y + _e5961_.member_7_), _e5290_.z, _e5290_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12191_ = vec4<f32>(_e5290_.x, _e5290_.y, (_e5290_.z + _e5961_.member_7_), _e5290_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12191_ = vec4<f32>(_e5290_.x, _e5290_.y, _e5290_.z, (_e5290_.w + _e5961_.member_7_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6201_ = phi_12191_;
                                                        phi_12192_ = _e6041_;
                                                        phi_12193_ = _e6017_;
                                                        phi_12194_ = _e5993_;
                                                        phi_12195_ = _e6201_;
                                                        phi_12196_ = _e6169_;
                                                        phi_12197_ = _e6137_;
                                                        phi_12198_ = _e6105_;
                                                        phi_12199_ = _e6073_;
                                                    } else {
                                                        phi_12192_ = _e4155_;
                                                        phi_12193_ = _e4159_;
                                                        phi_12194_ = _e4163_;
                                                        phi_12195_ = _e5290_;
                                                        phi_12196_ = _e5292_;
                                                        phi_12197_ = _e5294_;
                                                        phi_12198_ = _e5296_;
                                                        phi_12199_ = _e5298_;
                                                    }
                                                    let _e6203_ = phi_12192_;
                                                    let _e6205_ = phi_12193_;
                                                    let _e6207_ = phi_12194_;
                                                    let _e6209_ = phi_12195_;
                                                    let _e6211_ = phi_12196_;
                                                    let _e6213_ = phi_12197_;
                                                    let _e6215_ = phi_12198_;
                                                    let _e6217_ = phi_12199_;
                                                    phi_12200_ = _e6203_;
                                                    phi_12201_ = _e6205_;
                                                    phi_12202_ = _e6207_;
                                                    phi_12203_ = _e6209_;
                                                    phi_12204_ = _e6211_;
                                                    phi_12205_ = _e6213_;
                                                    phi_12206_ = _e6215_;
                                                    phi_12207_ = _e6217_;
                                                }
                                                let _e6229_ = phi_12200_;
                                                let _e6231_ = phi_12201_;
                                                let _e6233_ = phi_12202_;
                                                let _e6235_ = phi_12203_;
                                                let _e6237_ = phi_12204_;
                                                let _e6239_ = phi_12205_;
                                                let _e6241_ = phi_12206_;
                                                let _e6243_ = phi_12207_;
                                                phi_19610_ = _e5760_;
                                                phi_12208_ = _e6229_;
                                                phi_12209_ = _e6231_;
                                                phi_12210_ = _e6233_;
                                                phi_12211_ = _e6235_;
                                                phi_12212_ = _e6237_;
                                                phi_12213_ = _e6239_;
                                                phi_12214_ = _e6241_;
                                                phi_12215_ = _e6243_;
                                            }
                                            let _e6245_ = phi_19610_;
                                            let _e6247_ = phi_12208_;
                                            let _e6249_ = phi_12209_;
                                            let _e6251_ = phi_12210_;
                                            let _e6253_ = phi_12211_;
                                            let _e6255_ = phi_12212_;
                                            let _e6257_ = phi_12213_;
                                            let _e6259_ = phi_12214_;
                                            let _e6261_ = phi_12215_;
                                            phi_19609_ = _e6245_;
                                            phi_8257_ = _e6247_;
                                            phi_8260_ = _e5284_;
                                            phi_8262_ = _e6249_;
                                            phi_8264_ = _e5286_;
                                            phi_8266_ = _e6251_;
                                            phi_8268_ = _e5288_;
                                            phi_8270_ = _e6253_;
                                            phi_8272_ = _e6255_;
                                            phi_8274_ = _e6257_;
                                            phi_8276_ = _e6259_;
                                            phi_8278_ = _e6261_;
                                            phi_8280_ = (_e4177_ + 1u);
                                        } else {
                                            phi_19609_ = _e4153_;
                                            phi_8257_ = vec4<f32>();
                                            phi_8260_ = vec4<f32>();
                                            phi_8262_ = vec4<f32>();
                                            phi_8264_ = vec4<f32>();
                                            phi_8266_ = vec4<f32>();
                                            phi_8268_ = vec4<f32>();
                                            phi_8270_ = vec4<f32>();
                                            phi_8272_ = vec4<f32>();
                                            phi_8274_ = vec4<f32>();
                                            phi_8276_ = vec4<f32>();
                                            phi_8278_ = vec4<f32>();
                                            phi_8280_ = u32();
                                        }
                                        let _e6264_ = phi_19609_;
                                        let _e6266_ = phi_8257_;
                                        let _e6268_ = phi_8260_;
                                        let _e6270_ = phi_8262_;
                                        let _e6272_ = phi_8264_;
                                        let _e6274_ = phi_8266_;
                                        let _e6276_ = phi_8268_;
                                        let _e6278_ = phi_8270_;
                                        let _e6280_ = phi_8272_;
                                        let _e6282_ = phi_8274_;
                                        let _e6284_ = phi_8276_;
                                        let _e6286_ = phi_8278_;
                                        let _e6288_ = phi_8280_;
                                        phi_19264_ = _e6264_;
                                        phi_8256_ = _e6266_;
                                        phi_8259_ = _e6268_;
                                        phi_8261_ = _e6270_;
                                        phi_8263_ = _e6272_;
                                        phi_8265_ = _e6274_;
                                        phi_8267_ = _e6276_;
                                        phi_8269_ = _e6278_;
                                        phi_8271_ = _e6280_;
                                        phi_8273_ = _e6282_;
                                        phi_8275_ = _e6284_;
                                        phi_8277_ = _e6286_;
                                        phi_8279_ = _e6288_;
                                        phi_19608_ = _e6264_;
                                        if !(_e4178_) {
                                            break;
                                        }
                                    }
                                    let _e6291_ = phi_19608_;
                                    if _e6291_ {
                                        break;
                                    }
                                    if (_e134_ == 2u) {
                                        if _e288_ {
                                            let _e6293_ = (_e296_ * _e283_);
                                            if (_e282_ == 0u) {
                                                if _e131_ {
                                                    let _e6650_ = bitcast<u32>(_e724_.x);
                                                    let _e6651_ = (_e6650_ & 2139095040u);
                                                    if (_e6651_ == 2139095040u) {
                                                        phi_12243_ = true;
                                                    } else {
                                                        phi_12243_ = (_e6651_ == 0u);
                                                    }
                                                    let _e6655_ = phi_12243_;
                                                    let _e6659_ = bitcast<u32>(_e724_.y);
                                                    let _e6660_ = (_e6659_ & 2139095040u);
                                                    if (_e6660_ == 2139095040u) {
                                                        phi_12260_ = true;
                                                    } else {
                                                        phi_12260_ = (_e6660_ == 0u);
                                                    }
                                                    let _e6664_ = phi_12260_;
                                                    let _e6668_ = bitcast<u32>(_e724_.z);
                                                    let _e6669_ = (_e6668_ & 2139095040u);
                                                    if (_e6669_ == 2139095040u) {
                                                        phi_12277_ = true;
                                                    } else {
                                                        phi_12277_ = (_e6669_ == 0u);
                                                    }
                                                    let _e6673_ = phi_12277_;
                                                    let _e6677_ = local_56_;
                                                    let _e6682_ = local_57_;
                                                    let _e6688_ = local_58_;
                                                    let _e6694_ = local_59_;
                                                    let _e6699_ = bitcast<u32>(((((_e6677_.x * _e240_.x) + (_e6682_.y * _e240_.y)) + (_e6688_.z * _e240_.z)) + (_e6694_.w * _e240_.w)));
                                                    let _e6700_ = (_e6699_ & 2139095040u);
                                                    if (_e6700_ == 2139095040u) {
                                                        phi_12308_ = true;
                                                    } else {
                                                        phi_12308_ = (_e6700_ == 0u);
                                                    }
                                                    let _e6704_ = phi_12308_;
                                                    let _e6718_ = bitcast<u32>(((((_e6677_.x * _e254_.x) + (_e6682_.y * _e254_.y)) + (_e6688_.z * _e254_.z)) + (_e6694_.w * _e254_.w)));
                                                    let _e6719_ = (_e6718_ & 2139095040u);
                                                    if (_e6719_ == 2139095040u) {
                                                        phi_12339_ = true;
                                                    } else {
                                                        phi_12339_ = (_e6719_ == 0u);
                                                    }
                                                    let _e6723_ = phi_12339_;
                                                    let _e6737_ = bitcast<u32>(((((_e6677_.x * _e268_.x) + (_e6682_.y * _e268_.y)) + (_e6688_.z * _e268_.z)) + (_e6694_.w * _e268_.w)));
                                                    let _e6738_ = (_e6737_ & 2139095040u);
                                                    if (_e6738_ == 2139095040u) {
                                                        phi_12370_ = true;
                                                    } else {
                                                        phi_12370_ = (_e6738_ == 0u);
                                                    }
                                                    let _e6742_ = phi_12370_;
                                                    let _e6747_ = local_60_;
                                                    let _e6750_ = local_61_;
                                                    let _e6753_ = local_62_;
                                                    phi_12726_ = type_24_(vec4<f32>(bitcast<f32>(select(_e6699_, 0u, _e6704_)), bitcast<f32>(select(_e6718_, 0u, _e6723_)), bitcast<f32>(select(_e6737_, 0u, _e6742_)), 0f), vec4<f32>(0f, 0f, 0f, 0f), (_e6747_ * bitcast<f32>(select(_e6650_, 0u, _e6655_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6750_ * bitcast<f32>(select(_e6659_, 0u, _e6664_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6753_ * bitcast<f32>(select(_e6668_, 0u, _e6673_))), vec4<f32>(0f, 0f, 0f, 0f));
                                                } else {
                                                    let _e6393_ = bitcast<u32>(_e724_.x);
                                                    let _e6394_ = (_e6393_ & 2139095040u);
                                                    if (_e6394_ == 2139095040u) {
                                                        phi_12392_ = true;
                                                    } else {
                                                        phi_12392_ = (_e6394_ == 0u);
                                                    }
                                                    let _e6398_ = phi_12392_;
                                                    let _e6400_ = bitcast<f32>(select(_e6393_, 0u, _e6398_));
                                                    let _e6402_ = bitcast<u32>(_e724_.y);
                                                    let _e6403_ = (_e6402_ & 2139095040u);
                                                    if (_e6403_ == 2139095040u) {
                                                        phi_12409_ = true;
                                                    } else {
                                                        phi_12409_ = (_e6403_ == 0u);
                                                    }
                                                    let _e6407_ = phi_12409_;
                                                    let _e6409_ = bitcast<f32>(select(_e6402_, 0u, _e6407_));
                                                    let _e6411_ = bitcast<u32>(_e724_.z);
                                                    let _e6412_ = (_e6411_ & 2139095040u);
                                                    if (_e6412_ == 2139095040u) {
                                                        phi_12426_ = true;
                                                    } else {
                                                        phi_12426_ = (_e6412_ == 0u);
                                                    }
                                                    let _e6416_ = phi_12426_;
                                                    let _e6418_ = bitcast<f32>(select(_e6411_, 0u, _e6416_));
                                                    let _e6420_ = bitcast<u32>(_e724_.w);
                                                    let _e6421_ = (_e6420_ & 2139095040u);
                                                    if (_e6421_ == 2139095040u) {
                                                        phi_12443_ = true;
                                                    } else {
                                                        phi_12443_ = (_e6421_ == 0u);
                                                    }
                                                    let _e6425_ = phi_12443_;
                                                    let _e6427_ = bitcast<f32>(select(_e6420_, 0u, _e6425_));
                                                    let _e6429_ = bitcast<u32>(_e722_.x);
                                                    let _e6430_ = (_e6429_ & 2139095040u);
                                                    if (_e6430_ == 2139095040u) {
                                                        phi_12460_ = true;
                                                    } else {
                                                        phi_12460_ = (_e6430_ == 0u);
                                                    }
                                                    let _e6434_ = phi_12460_;
                                                    let _e6436_ = bitcast<f32>(select(_e6429_, 0u, _e6434_));
                                                    let _e6438_ = bitcast<u32>(_e722_.y);
                                                    let _e6439_ = (_e6438_ & 2139095040u);
                                                    if (_e6439_ == 2139095040u) {
                                                        phi_12477_ = true;
                                                    } else {
                                                        phi_12477_ = (_e6439_ == 0u);
                                                    }
                                                    let _e6443_ = phi_12477_;
                                                    let _e6445_ = bitcast<f32>(select(_e6438_, 0u, _e6443_));
                                                    let _e6447_ = (0.5f * (_e6400_ + _e6409_));
                                                    let _e6449_ = (0.5f * (_e6400_ - _e6409_));
                                                    let _e6451_ = (0.5f * (_e6418_ + _e6427_));
                                                    let _e6453_ = (0.5f * (_e6418_ - _e6427_));
                                                    let _e6455_ = (0.5f * (_e6436_ + _e6445_));
                                                    let _e6457_ = (0.5f * (_e6436_ - _e6445_));
                                                    let _e6459_ = local_48_;
                                                    let _e6462_ = local_49_;
                                                    let _e6464_ = (_e6459_.x + _e6462_.x);
                                                    let _e6466_ = local_50_;
                                                    let _e6469_ = local_51_;
                                                    let _e6471_ = (_e6466_.y + _e6469_.y);
                                                    let _e6473_ = local_52_;
                                                    let _e6476_ = local_53_;
                                                    let _e6478_ = (_e6473_.z + _e6476_.z);
                                                    let _e6480_ = local_54_;
                                                    let _e6483_ = local_55_;
                                                    let _e6485_ = (_e6480_.w + _e6483_.w);
                                                    let _e6486_ = (_e6459_.x - _e6462_.x);
                                                    let _e6487_ = (_e6466_.y - _e6469_.y);
                                                    let _e6488_ = (_e6473_.z - _e6476_.z);
                                                    let _e6489_ = (_e6480_.w - _e6483_.w);
                                                    let _e6500_ = ((((_e6464_ * _e240_.x) + (_e6471_ * _e240_.y)) + (_e6478_ * _e240_.z)) + (_e6485_ * _e240_.w));
                                                    let _e6511_ = ((((_e6486_ * _e247_.x) + (_e6487_ * _e247_.y)) + (_e6488_ * _e247_.z)) + (_e6489_ * _e247_.w));
                                                    let _e6522_ = ((((_e6464_ * _e254_.x) + (_e6471_ * _e254_.y)) + (_e6478_ * _e254_.z)) + (_e6485_ * _e254_.w));
                                                    let _e6533_ = ((((_e6486_ * _e261_.x) + (_e6487_ * _e261_.y)) + (_e6488_ * _e261_.z)) + (_e6489_ * _e261_.w));
                                                    let _e6544_ = ((((_e6464_ * _e268_.x) + (_e6471_ * _e268_.y)) + (_e6478_ * _e268_.z)) + (_e6485_ * _e268_.w));
                                                    let _e6555_ = ((((_e6486_ * _e275_.x) + (_e6487_ * _e275_.y)) + (_e6488_ * _e275_.z)) + (_e6489_ * _e275_.w));
                                                    let _e6558_ = bitcast<u32>((0.5f * (_e6500_ + _e6511_)));
                                                    let _e6559_ = (_e6558_ & 2139095040u);
                                                    if (_e6559_ == 2139095040u) {
                                                        phi_12597_ = true;
                                                    } else {
                                                        phi_12597_ = (_e6559_ == 0u);
                                                    }
                                                    let _e6563_ = phi_12597_;
                                                    let _e6568_ = bitcast<u32>((0.5f * (_e6500_ - _e6511_)));
                                                    let _e6569_ = (_e6568_ & 2139095040u);
                                                    if (_e6569_ == 2139095040u) {
                                                        phi_12615_ = true;
                                                    } else {
                                                        phi_12615_ = (_e6569_ == 0u);
                                                    }
                                                    let _e6573_ = phi_12615_;
                                                    let _e6578_ = bitcast<u32>((0.5f * (_e6522_ + _e6533_)));
                                                    let _e6579_ = (_e6578_ & 2139095040u);
                                                    if (_e6579_ == 2139095040u) {
                                                        phi_12633_ = true;
                                                    } else {
                                                        phi_12633_ = (_e6579_ == 0u);
                                                    }
                                                    let _e6583_ = phi_12633_;
                                                    let _e6588_ = bitcast<u32>((0.5f * (_e6522_ - _e6533_)));
                                                    let _e6589_ = (_e6588_ & 2139095040u);
                                                    if (_e6589_ == 2139095040u) {
                                                        phi_12651_ = true;
                                                    } else {
                                                        phi_12651_ = (_e6589_ == 0u);
                                                    }
                                                    let _e6593_ = phi_12651_;
                                                    let _e6599_ = bitcast<u32>((0.5f * (_e6544_ + _e6555_)));
                                                    let _e6600_ = (_e6599_ & 2139095040u);
                                                    if (_e6600_ == 2139095040u) {
                                                        phi_12670_ = true;
                                                    } else {
                                                        phi_12670_ = (_e6600_ == 0u);
                                                    }
                                                    let _e6604_ = phi_12670_;
                                                    let _e6609_ = bitcast<u32>((0.5f * (_e6544_ - _e6555_)));
                                                    let _e6610_ = (_e6609_ & 2139095040u);
                                                    if (_e6610_ == 2139095040u) {
                                                        phi_12688_ = true;
                                                    } else {
                                                        phi_12688_ = (_e6610_ == 0u);
                                                    }
                                                    let _e6614_ = phi_12688_;
                                                    phi_12726_ = type_24_(vec4<f32>(bitcast<f32>(select(_e6558_, 0u, _e6563_)), bitcast<f32>(select(_e6568_, 0u, _e6573_)), bitcast<f32>(select(_e6578_, 0u, _e6583_)), bitcast<f32>(select(_e6588_, 0u, _e6593_))), vec4<f32>(bitcast<f32>(select(_e6599_, 0u, _e6604_)), bitcast<f32>(select(_e6609_, 0u, _e6614_)), 0f, 0f), vec4<f32>((_e6464_ * _e6447_), (_e6471_ * _e6447_), (_e6478_ * _e6447_), (_e6485_ * _e6447_)), vec4<f32>((_e6486_ * _e6449_), (_e6487_ * _e6449_), (_e6488_ * _e6449_), (_e6489_ * _e6449_)), vec4<f32>((_e6464_ * _e6451_), (_e6471_ * _e6451_), (_e6478_ * _e6451_), (_e6485_ * _e6451_)), vec4<f32>((_e6486_ * _e6453_), (_e6487_ * _e6453_), (_e6488_ * _e6453_), (_e6489_ * _e6453_)), vec4<f32>((_e6464_ * _e6455_), (_e6471_ * _e6455_), (_e6478_ * _e6455_), (_e6485_ * _e6455_)), vec4<f32>((_e6486_ * _e6457_), (_e6487_ * _e6457_), (_e6488_ * _e6457_), (_e6489_ * _e6457_)));
                                                }
                                                let _e6757_ = phi_12726_;
                                                let _e6765_ = (_e6293_ < _e99_);
                                                if _e6765_ {
                                                    if _e6765_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6293_] = _e6757_.member;
                                                }
                                                if _e131_ {
                                                } else {
                                                    let _e6768_ = (_e6293_ + 1u);
                                                    let _e6770_ = (_e6768_ < _e99_);
                                                    if _e6770_ {
                                                        if _e6770_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6768_] = _e6757_.member_1_;
                                                    }
                                                }
                                                phi_12921_ = _e6757_.member_7_;
                                                phi_12922_ = _e6757_.member_6_;
                                                phi_12923_ = _e6757_.member_5_;
                                                phi_12924_ = _e6757_.member_4_;
                                                phi_12925_ = _e6757_.member_3_;
                                                phi_12926_ = _e6757_.member_2_;
                                            } else {
                                                let _e6296_ = local_40_;
                                                let _e6298_ = bitcast<u32>(_e6296_.x);
                                                let _e6299_ = (_e6298_ & 2139095040u);
                                                if (_e6299_ == 2139095040u) {
                                                    phi_12770_ = true;
                                                } else {
                                                    phi_12770_ = (_e6299_ == 0u);
                                                }
                                                let _e6303_ = phi_12770_;
                                                let _e6307_ = local_41_;
                                                let _e6309_ = bitcast<u32>(_e6307_.y);
                                                let _e6310_ = (_e6309_ & 2139095040u);
                                                if (_e6310_ == 2139095040u) {
                                                    phi_12787_ = true;
                                                } else {
                                                    phi_12787_ = (_e6310_ == 0u);
                                                }
                                                let _e6314_ = phi_12787_;
                                                let _e6318_ = local_42_;
                                                let _e6320_ = bitcast<u32>(_e6318_.z);
                                                let _e6321_ = (_e6320_ & 2139095040u);
                                                if (_e6321_ == 2139095040u) {
                                                    phi_12804_ = true;
                                                } else {
                                                    phi_12804_ = (_e6321_ == 0u);
                                                }
                                                let _e6325_ = phi_12804_;
                                                let _e6329_ = local_43_;
                                                let _e6331_ = bitcast<u32>(_e6329_.w);
                                                let _e6332_ = (_e6331_ & 2139095040u);
                                                if (_e6332_ == 2139095040u) {
                                                    phi_12821_ = true;
                                                } else {
                                                    phi_12821_ = (_e6332_ == 0u);
                                                }
                                                let _e6336_ = phi_12821_;
                                                let _e6340_ = (_e6293_ < _e99_);
                                                if _e6340_ {
                                                    if _e6340_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6293_] = vec4<f32>(bitcast<f32>(select(_e6298_, 0u, _e6303_)), bitcast<f32>(select(_e6309_, 0u, _e6314_)), bitcast<f32>(select(_e6320_, 0u, _e6325_)), bitcast<f32>(select(_e6331_, 0u, _e6336_)));
                                                }
                                                if _e131_ {
                                                } else {
                                                    let _e6343_ = (_e6293_ + 1u);
                                                    let _e6345_ = local_44_;
                                                    let _e6347_ = bitcast<u32>(_e6345_.x);
                                                    let _e6348_ = (_e6347_ & 2139095040u);
                                                    if (_e6348_ == 2139095040u) {
                                                        phi_12853_ = true;
                                                    } else {
                                                        phi_12853_ = (_e6348_ == 0u);
                                                    }
                                                    let _e6352_ = phi_12853_;
                                                    let _e6356_ = local_45_;
                                                    let _e6358_ = bitcast<u32>(_e6356_.y);
                                                    let _e6359_ = (_e6358_ & 2139095040u);
                                                    if (_e6359_ == 2139095040u) {
                                                        phi_12870_ = true;
                                                    } else {
                                                        phi_12870_ = (_e6359_ == 0u);
                                                    }
                                                    let _e6363_ = phi_12870_;
                                                    let _e6367_ = local_46_;
                                                    let _e6369_ = bitcast<u32>(_e6367_.z);
                                                    let _e6370_ = (_e6369_ & 2139095040u);
                                                    if (_e6370_ == 2139095040u) {
                                                        phi_12887_ = true;
                                                    } else {
                                                        phi_12887_ = (_e6370_ == 0u);
                                                    }
                                                    let _e6374_ = phi_12887_;
                                                    let _e6378_ = local_47_;
                                                    let _e6380_ = bitcast<u32>(_e6378_.w);
                                                    let _e6381_ = (_e6380_ & 2139095040u);
                                                    if (_e6381_ == 2139095040u) {
                                                        phi_12904_ = true;
                                                    } else {
                                                        phi_12904_ = (_e6381_ == 0u);
                                                    }
                                                    let _e6385_ = phi_12904_;
                                                    let _e6389_ = (_e6343_ < _e99_);
                                                    if _e6389_ {
                                                        if _e6389_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6343_] = vec4<f32>(bitcast<f32>(select(_e6347_, 0u, _e6352_)), bitcast<f32>(select(_e6358_, 0u, _e6363_)), bitcast<f32>(select(_e6369_, 0u, _e6374_)), bitcast<f32>(select(_e6380_, 0u, _e6385_)));
                                                    }
                                                }
                                                phi_12921_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12922_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12923_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12924_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12925_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12926_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e6774_ = phi_12921_;
                                            let _e6776_ = phi_12922_;
                                            let _e6778_ = phi_12923_;
                                            let _e6780_ = phi_12924_;
                                            let _e6782_ = phi_12925_;
                                            let _e6784_ = phi_12926_;
                                            if _e279_ {
                                                let _e6787_ = ((_e297_ * _e283_) + (_e296_ * _e284_));
                                                if _e131_ {
                                                    let _e6984_ = local_79_;
                                                    let _e6986_ = bitcast<u32>(_e6984_.x);
                                                    let _e6987_ = (_e6986_ & 2139095040u);
                                                    if (_e6987_ == 2139095040u) {
                                                        phi_12947_ = true;
                                                    } else {
                                                        phi_12947_ = (_e6987_ == 0u);
                                                    }
                                                    let _e6991_ = phi_12947_;
                                                    let _e6995_ = local_80_;
                                                    let _e6997_ = bitcast<u32>(_e6995_.y);
                                                    let _e6998_ = (_e6997_ & 2139095040u);
                                                    if (_e6998_ == 2139095040u) {
                                                        phi_12964_ = true;
                                                    } else {
                                                        phi_12964_ = (_e6998_ == 0u);
                                                    }
                                                    let _e7002_ = phi_12964_;
                                                    let _e7006_ = local_81_;
                                                    let _e7008_ = bitcast<u32>(_e7006_.z);
                                                    let _e7009_ = (_e7008_ & 2139095040u);
                                                    if (_e7009_ == 2139095040u) {
                                                        phi_12981_ = true;
                                                    } else {
                                                        phi_12981_ = (_e7009_ == 0u);
                                                    }
                                                    let _e7013_ = phi_12981_;
                                                    let _e7017_ = local_82_;
                                                    let _e7019_ = bitcast<u32>(_e7017_.w);
                                                    let _e7020_ = (_e7019_ & 2139095040u);
                                                    if (_e7020_ == 2139095040u) {
                                                        phi_12998_ = true;
                                                    } else {
                                                        phi_12998_ = (_e7020_ == 0u);
                                                    }
                                                    let _e7024_ = phi_12998_;
                                                    let _e7028_ = (_e6787_ < _e99_);
                                                    if _e7028_ {
                                                        if _e7028_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6787_] = vec4<f32>(bitcast<f32>(select(_e6986_, 0u, _e6991_)), bitcast<f32>(select(_e6997_, 0u, _e7002_)), bitcast<f32>(select(_e7008_, 0u, _e7013_)), bitcast<f32>(select(_e7019_, 0u, _e7024_)));
                                                    }
                                                    let _e7031_ = (_e6787_ + 1u);
                                                    let _e7033_ = local_83_;
                                                    let _e7035_ = bitcast<u32>(_e7033_.x);
                                                    let _e7036_ = (_e7035_ & 2139095040u);
                                                    if (_e7036_ == 2139095040u) {
                                                        phi_13027_ = true;
                                                    } else {
                                                        phi_13027_ = (_e7036_ == 0u);
                                                    }
                                                    let _e7040_ = phi_13027_;
                                                    let _e7044_ = local_84_;
                                                    let _e7046_ = bitcast<u32>(_e7044_.y);
                                                    let _e7047_ = (_e7046_ & 2139095040u);
                                                    if (_e7047_ == 2139095040u) {
                                                        phi_13044_ = true;
                                                    } else {
                                                        phi_13044_ = (_e7047_ == 0u);
                                                    }
                                                    let _e7051_ = phi_13044_;
                                                    let _e7055_ = local_85_;
                                                    let _e7057_ = bitcast<u32>(_e7055_.z);
                                                    let _e7058_ = (_e7057_ & 2139095040u);
                                                    if (_e7058_ == 2139095040u) {
                                                        phi_13061_ = true;
                                                    } else {
                                                        phi_13061_ = (_e7058_ == 0u);
                                                    }
                                                    let _e7062_ = phi_13061_;
                                                    let _e7066_ = local_86_;
                                                    let _e7068_ = bitcast<u32>(_e7066_.w);
                                                    let _e7069_ = (_e7068_ & 2139095040u);
                                                    if (_e7069_ == 2139095040u) {
                                                        phi_13078_ = true;
                                                    } else {
                                                        phi_13078_ = (_e7069_ == 0u);
                                                    }
                                                    let _e7073_ = phi_13078_;
                                                    let _e7077_ = (_e7031_ < _e99_);
                                                    if _e7077_ {
                                                        if _e7077_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e7031_] = vec4<f32>(bitcast<f32>(select(_e7035_, 0u, _e7040_)), bitcast<f32>(select(_e7046_, 0u, _e7051_)), bitcast<f32>(select(_e7057_, 0u, _e7062_)), bitcast<f32>(select(_e7068_, 0u, _e7073_)));
                                                    }
                                                } else {
                                                    let _e6789_ = local_63_;
                                                    let _e6791_ = bitcast<u32>(_e6789_.x);
                                                    let _e6792_ = (_e6791_ & 2139095040u);
                                                    if (_e6792_ == 2139095040u) {
                                                        phi_13106_ = true;
                                                    } else {
                                                        phi_13106_ = (_e6792_ == 0u);
                                                    }
                                                    let _e6796_ = phi_13106_;
                                                    let _e6800_ = local_64_;
                                                    let _e6802_ = bitcast<u32>(_e6800_.y);
                                                    let _e6803_ = (_e6802_ & 2139095040u);
                                                    if (_e6803_ == 2139095040u) {
                                                        phi_13123_ = true;
                                                    } else {
                                                        phi_13123_ = (_e6803_ == 0u);
                                                    }
                                                    let _e6807_ = phi_13123_;
                                                    let _e6811_ = local_65_;
                                                    let _e6813_ = bitcast<u32>(_e6811_.z);
                                                    let _e6814_ = (_e6813_ & 2139095040u);
                                                    if (_e6814_ == 2139095040u) {
                                                        phi_13140_ = true;
                                                    } else {
                                                        phi_13140_ = (_e6814_ == 0u);
                                                    }
                                                    let _e6818_ = phi_13140_;
                                                    let _e6822_ = local_66_;
                                                    let _e6824_ = bitcast<u32>(_e6822_.w);
                                                    let _e6825_ = (_e6824_ & 2139095040u);
                                                    if (_e6825_ == 2139095040u) {
                                                        phi_13157_ = true;
                                                    } else {
                                                        phi_13157_ = (_e6825_ == 0u);
                                                    }
                                                    let _e6829_ = phi_13157_;
                                                    let _e6833_ = (_e6787_ < _e99_);
                                                    if _e6833_ {
                                                        if _e6833_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6787_] = vec4<f32>(bitcast<f32>(select(_e6791_, 0u, _e6796_)), bitcast<f32>(select(_e6802_, 0u, _e6807_)), bitcast<f32>(select(_e6813_, 0u, _e6818_)), bitcast<f32>(select(_e6824_, 0u, _e6829_)));
                                                    }
                                                    let _e6836_ = (_e6787_ + 1u);
                                                    let _e6838_ = local_67_;
                                                    let _e6840_ = bitcast<u32>(_e6838_.x);
                                                    let _e6841_ = (_e6840_ & 2139095040u);
                                                    if (_e6841_ == 2139095040u) {
                                                        phi_13186_ = true;
                                                    } else {
                                                        phi_13186_ = (_e6841_ == 0u);
                                                    }
                                                    let _e6845_ = phi_13186_;
                                                    let _e6849_ = local_68_;
                                                    let _e6851_ = bitcast<u32>(_e6849_.y);
                                                    let _e6852_ = (_e6851_ & 2139095040u);
                                                    if (_e6852_ == 2139095040u) {
                                                        phi_13203_ = true;
                                                    } else {
                                                        phi_13203_ = (_e6852_ == 0u);
                                                    }
                                                    let _e6856_ = phi_13203_;
                                                    let _e6860_ = local_69_;
                                                    let _e6862_ = bitcast<u32>(_e6860_.z);
                                                    let _e6863_ = (_e6862_ & 2139095040u);
                                                    if (_e6863_ == 2139095040u) {
                                                        phi_13220_ = true;
                                                    } else {
                                                        phi_13220_ = (_e6863_ == 0u);
                                                    }
                                                    let _e6867_ = phi_13220_;
                                                    let _e6871_ = local_70_;
                                                    let _e6873_ = bitcast<u32>(_e6871_.w);
                                                    let _e6874_ = (_e6873_ & 2139095040u);
                                                    if (_e6874_ == 2139095040u) {
                                                        phi_13237_ = true;
                                                    } else {
                                                        phi_13237_ = (_e6874_ == 0u);
                                                    }
                                                    let _e6878_ = phi_13237_;
                                                    let _e6882_ = (_e6836_ < _e99_);
                                                    if _e6882_ {
                                                        if _e6882_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6836_] = vec4<f32>(bitcast<f32>(select(_e6840_, 0u, _e6845_)), bitcast<f32>(select(_e6851_, 0u, _e6856_)), bitcast<f32>(select(_e6862_, 0u, _e6867_)), bitcast<f32>(select(_e6873_, 0u, _e6878_)));
                                                    }
                                                    let _e6885_ = (_e6787_ + 2u);
                                                    let _e6887_ = local_71_;
                                                    let _e6889_ = bitcast<u32>(_e6887_.x);
                                                    let _e6890_ = (_e6889_ & 2139095040u);
                                                    if (_e6890_ == 2139095040u) {
                                                        phi_13266_ = true;
                                                    } else {
                                                        phi_13266_ = (_e6890_ == 0u);
                                                    }
                                                    let _e6894_ = phi_13266_;
                                                    let _e6898_ = local_72_;
                                                    let _e6900_ = bitcast<u32>(_e6898_.y);
                                                    let _e6901_ = (_e6900_ & 2139095040u);
                                                    if (_e6901_ == 2139095040u) {
                                                        phi_13283_ = true;
                                                    } else {
                                                        phi_13283_ = (_e6901_ == 0u);
                                                    }
                                                    let _e6905_ = phi_13283_;
                                                    let _e6909_ = local_73_;
                                                    let _e6911_ = bitcast<u32>(_e6909_.z);
                                                    let _e6912_ = (_e6911_ & 2139095040u);
                                                    if (_e6912_ == 2139095040u) {
                                                        phi_13300_ = true;
                                                    } else {
                                                        phi_13300_ = (_e6912_ == 0u);
                                                    }
                                                    let _e6916_ = phi_13300_;
                                                    let _e6920_ = local_74_;
                                                    let _e6922_ = bitcast<u32>(_e6920_.w);
                                                    let _e6923_ = (_e6922_ & 2139095040u);
                                                    if (_e6923_ == 2139095040u) {
                                                        phi_13317_ = true;
                                                    } else {
                                                        phi_13317_ = (_e6923_ == 0u);
                                                    }
                                                    let _e6927_ = phi_13317_;
                                                    let _e6931_ = (_e6885_ < _e99_);
                                                    if _e6931_ {
                                                        if _e6931_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6885_] = vec4<f32>(bitcast<f32>(select(_e6889_, 0u, _e6894_)), bitcast<f32>(select(_e6900_, 0u, _e6905_)), bitcast<f32>(select(_e6911_, 0u, _e6916_)), bitcast<f32>(select(_e6922_, 0u, _e6927_)));
                                                    }
                                                    let _e6934_ = (_e6787_ + 3u);
                                                    let _e6936_ = local_75_;
                                                    let _e6938_ = bitcast<u32>(_e6936_.x);
                                                    let _e6939_ = (_e6938_ & 2139095040u);
                                                    if (_e6939_ == 2139095040u) {
                                                        phi_13346_ = true;
                                                    } else {
                                                        phi_13346_ = (_e6939_ == 0u);
                                                    }
                                                    let _e6943_ = phi_13346_;
                                                    let _e6947_ = local_76_;
                                                    let _e6949_ = bitcast<u32>(_e6947_.y);
                                                    let _e6950_ = (_e6949_ & 2139095040u);
                                                    if (_e6950_ == 2139095040u) {
                                                        phi_13363_ = true;
                                                    } else {
                                                        phi_13363_ = (_e6950_ == 0u);
                                                    }
                                                    let _e6954_ = phi_13363_;
                                                    let _e6958_ = local_77_;
                                                    let _e6960_ = bitcast<u32>(_e6958_.z);
                                                    let _e6961_ = (_e6960_ & 2139095040u);
                                                    if (_e6961_ == 2139095040u) {
                                                        phi_13380_ = true;
                                                    } else {
                                                        phi_13380_ = (_e6961_ == 0u);
                                                    }
                                                    let _e6965_ = phi_13380_;
                                                    let _e6969_ = local_78_;
                                                    let _e6971_ = bitcast<u32>(_e6969_.w);
                                                    let _e6972_ = (_e6971_ & 2139095040u);
                                                    if (_e6972_ == 2139095040u) {
                                                        phi_13397_ = true;
                                                    } else {
                                                        phi_13397_ = (_e6972_ == 0u);
                                                    }
                                                    let _e6976_ = phi_13397_;
                                                    let _e6980_ = (_e6934_ < _e99_);
                                                    if _e6980_ {
                                                        if _e6980_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6934_] = vec4<f32>(bitcast<f32>(select(_e6938_, 0u, _e6943_)), bitcast<f32>(select(_e6949_, 0u, _e6954_)), bitcast<f32>(select(_e6960_, 0u, _e6965_)), bitcast<f32>(select(_e6971_, 0u, _e6976_)));
                                                    }
                                                }
                                            }
                                            phi_13414_ = _e6774_;
                                            phi_13415_ = _e6776_;
                                            phi_13416_ = _e6778_;
                                            phi_13417_ = _e6780_;
                                            phi_13418_ = _e6782_;
                                            phi_13419_ = _e6784_;
                                        } else {
                                            phi_13414_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13415_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13416_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13417_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13418_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13419_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7081_ = phi_13414_;
                                        let _e7083_ = phi_13415_;
                                        let _e7085_ = phi_13416_;
                                        let _e7087_ = phi_13417_;
                                        let _e7089_ = phi_13418_;
                                        let _e7091_ = phi_13419_;
                                        let _e7094_ = (((_e125_ * _e119_) + _e140_) * 20u);
                                        let _e7096_ = local_87_;
                                        let _e7099_ = local_88_;
                                        let _e7102_ = local_89_;
                                        let _e7105_ = local_90_;
                                        let _e7107_ = (_e105_ & 255u);
                                        let _e7108_ = bitcast<u32>(_e7096_.x);
                                        let _e7109_ = (_e7108_ & 2139095040u);
                                        if (_e7109_ == 2139095040u) {
                                            phi_13439_ = true;
                                        } else {
                                            phi_13439_ = (_e7109_ == 0u);
                                        }
                                        let _e7113_ = phi_13439_;
                                        let _e7116_ = bitcast<u32>(_e7099_.y);
                                        let _e7117_ = (_e7116_ & 2139095040u);
                                        if (_e7117_ == 2139095040u) {
                                            phi_13455_ = true;
                                        } else {
                                            phi_13455_ = (_e7117_ == 0u);
                                        }
                                        let _e7121_ = phi_13455_;
                                        let _e7124_ = bitcast<u32>(_e7102_.z);
                                        let _e7125_ = (_e7124_ & 2139095040u);
                                        if (_e7125_ == 2139095040u) {
                                            phi_13471_ = true;
                                        } else {
                                            phi_13471_ = (_e7125_ == 0u);
                                        }
                                        let _e7129_ = phi_13471_;
                                        let _e7132_ = bitcast<u32>(_e7105_.w);
                                        let _e7133_ = (_e7132_ & 2139095040u);
                                        if (_e7133_ == 2139095040u) {
                                            phi_13487_ = true;
                                        } else {
                                            phi_13487_ = (_e7133_ == 0u);
                                        }
                                        let _e7137_ = phi_13487_;
                                        let _e7140_ = (_e7107_ < 1024u);
                                        if _e7140_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7107_] = bitcast<f32>(select(_e7108_, 0u, _e7113_));
                                        let _e7142_ = (256u + _e7107_);
                                        let _e7143_ = (_e7142_ < 1024u);
                                        if _e7143_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7142_] = bitcast<f32>(select(_e7116_, 0u, _e7121_));
                                        let _e7145_ = (512u + _e7107_);
                                        let _e7146_ = (_e7145_ < 1024u);
                                        if _e7146_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7145_] = bitcast<f32>(select(_e7124_, 0u, _e7129_));
                                        let _e7148_ = (768u + _e7107_);
                                        let _e7149_ = (_e7148_ < 1024u);
                                        if _e7149_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7148_] = bitcast<f32>(select(_e7132_, 0u, _e7137_));
                                        workgroupBarrier();
                                        phi_13521_ = 128u;
                                        loop {
                                            let _e7152_ = phi_13521_;
                                            let _e7153_ = (_e7152_ > 0u);
                                            if _e7153_ {
                                                if (_e7107_ < _e7152_) {
                                                    let _e7155_ = (_e7107_ + _e7152_);
                                                    if (_e7155_ < 1024u) {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7158_ = scan_scratch[_e7155_];
                                                    if _e7140_ {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7159_ = scan_scratch[_e7107_];
                                                    scan_scratch[_e7107_] = (_e7159_ + _e7158_);
                                                    let _e7161_ = (256u + _e7155_);
                                                    if (_e7161_ < 1024u) {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7164_ = scan_scratch[_e7161_];
                                                    if _e7143_ {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7165_ = scan_scratch[_e7142_];
                                                    scan_scratch[_e7142_] = (_e7165_ + _e7164_);
                                                    let _e7167_ = (512u + _e7155_);
                                                    if (_e7167_ < 1024u) {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7170_ = scan_scratch[_e7167_];
                                                    if _e7146_ {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7171_ = scan_scratch[_e7145_];
                                                    scan_scratch[_e7145_] = (_e7171_ + _e7170_);
                                                    let _e7173_ = (768u + _e7155_);
                                                    if (_e7173_ < 1024u) {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7176_ = scan_scratch[_e7173_];
                                                    if _e7149_ {
                                                    } else {
                                                        phi_19637_ = true;
                                                        break;
                                                    }
                                                    let _e7177_ = scan_scratch[_e7148_];
                                                    scan_scratch[_e7148_] = (_e7177_ + _e7176_);
                                                }
                                                workgroupBarrier();
                                                phi_13522_ = (_e7152_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_13522_ = u32();
                                            }
                                            let _e7182_ = phi_13522_;
                                            phi_13521_ = _e7182_;
                                            phi_19637_ = _e6291_;
                                            if !(_e7153_) {
                                                break;
                                            }
                                        }
                                        let _e7185_ = phi_19637_;
                                        if _e7185_ {
                                            break;
                                        }
                                        let _e7187_ = scan_scratch[0];
                                        let _e7188_ = bitcast<u32>(_e7187_);
                                        let _e7189_ = (_e7188_ & 2139095040u);
                                        if (_e7189_ == 2139095040u) {
                                            phi_13622_ = true;
                                        } else {
                                            phi_13622_ = (_e7189_ == 0u);
                                        }
                                        let _e7193_ = phi_13622_;
                                        let _e7197_ = scan_scratch[256];
                                        let _e7198_ = bitcast<u32>(_e7197_);
                                        let _e7199_ = (_e7198_ & 2139095040u);
                                        if (_e7199_ == 2139095040u) {
                                            phi_13640_ = true;
                                        } else {
                                            phi_13640_ = (_e7199_ == 0u);
                                        }
                                        let _e7203_ = phi_13640_;
                                        let _e7207_ = scan_scratch[512];
                                        let _e7208_ = bitcast<u32>(_e7207_);
                                        let _e7209_ = (_e7208_ & 2139095040u);
                                        if (_e7209_ == 2139095040u) {
                                            phi_13658_ = true;
                                        } else {
                                            phi_13658_ = (_e7209_ == 0u);
                                        }
                                        let _e7213_ = phi_13658_;
                                        let _e7217_ = scan_scratch[768];
                                        let _e7218_ = bitcast<u32>(_e7217_);
                                        let _e7219_ = (_e7218_ & 2139095040u);
                                        if (_e7219_ == 2139095040u) {
                                            phi_13676_ = true;
                                        } else {
                                            phi_13676_ = (_e7219_ == 0u);
                                        }
                                        let _e7223_ = phi_13676_;
                                        workgroupBarrier();
                                        let _e7226_ = (_e105_ == 0u);
                                        if _e7226_ {
                                            let _e7228_ = (_e7094_ < _e101_);
                                            if _e7228_ {
                                                if _e7228_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7094_] = vec4<f32>(bitcast<f32>(select(_e7188_, 0u, _e7193_)), bitcast<f32>(select(_e7198_, 0u, _e7203_)), bitcast<f32>(select(_e7208_, 0u, _e7213_)), bitcast<f32>(select(_e7218_, 0u, _e7223_)));
                                            }
                                        }
                                        let _e7231_ = (_e7094_ + 1u);
                                        let _e7233_ = local_91_;
                                        let _e7236_ = local_92_;
                                        let _e7239_ = local_93_;
                                        let _e7242_ = local_94_;
                                        let _e7244_ = bitcast<u32>(_e7233_.x);
                                        let _e7245_ = (_e7244_ & 2139095040u);
                                        if (_e7245_ == 2139095040u) {
                                            phi_13713_ = true;
                                        } else {
                                            phi_13713_ = (_e7245_ == 0u);
                                        }
                                        let _e7249_ = phi_13713_;
                                        let _e7252_ = bitcast<u32>(_e7236_.y);
                                        let _e7253_ = (_e7252_ & 2139095040u);
                                        if (_e7253_ == 2139095040u) {
                                            phi_13729_ = true;
                                        } else {
                                            phi_13729_ = (_e7253_ == 0u);
                                        }
                                        let _e7257_ = phi_13729_;
                                        let _e7260_ = bitcast<u32>(_e7239_.z);
                                        let _e7261_ = (_e7260_ & 2139095040u);
                                        if (_e7261_ == 2139095040u) {
                                            phi_13745_ = true;
                                        } else {
                                            phi_13745_ = (_e7261_ == 0u);
                                        }
                                        let _e7265_ = phi_13745_;
                                        let _e7268_ = bitcast<u32>(_e7242_.w);
                                        let _e7269_ = (_e7268_ & 2139095040u);
                                        if (_e7269_ == 2139095040u) {
                                            phi_13761_ = true;
                                        } else {
                                            phi_13761_ = (_e7269_ == 0u);
                                        }
                                        let _e7273_ = phi_13761_;
                                        if _e7140_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7107_] = bitcast<f32>(select(_e7244_, 0u, _e7249_));
                                        if _e7143_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7142_] = bitcast<f32>(select(_e7252_, 0u, _e7257_));
                                        if _e7146_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7145_] = bitcast<f32>(select(_e7260_, 0u, _e7265_));
                                        if _e7149_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7148_] = bitcast<f32>(select(_e7268_, 0u, _e7273_));
                                        workgroupBarrier();
                                        phi_13795_ = 128u;
                                        loop {
                                            let _e7277_ = phi_13795_;
                                            let _e7278_ = (_e7277_ > 0u);
                                            if _e7278_ {
                                                if (_e7107_ < _e7277_) {
                                                    let _e7280_ = (_e7107_ + _e7277_);
                                                    if (_e7280_ < 1024u) {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7283_ = scan_scratch[_e7280_];
                                                    if _e7140_ {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7284_ = scan_scratch[_e7107_];
                                                    scan_scratch[_e7107_] = (_e7284_ + _e7283_);
                                                    let _e7286_ = (256u + _e7280_);
                                                    if (_e7286_ < 1024u) {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7289_ = scan_scratch[_e7286_];
                                                    if _e7143_ {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7290_ = scan_scratch[_e7142_];
                                                    scan_scratch[_e7142_] = (_e7290_ + _e7289_);
                                                    let _e7292_ = (512u + _e7280_);
                                                    if (_e7292_ < 1024u) {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7295_ = scan_scratch[_e7292_];
                                                    if _e7146_ {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7296_ = scan_scratch[_e7145_];
                                                    scan_scratch[_e7145_] = (_e7296_ + _e7295_);
                                                    let _e7298_ = (768u + _e7280_);
                                                    if (_e7298_ < 1024u) {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7301_ = scan_scratch[_e7298_];
                                                    if _e7149_ {
                                                    } else {
                                                        phi_19766_ = true;
                                                        break;
                                                    }
                                                    let _e7302_ = scan_scratch[_e7148_];
                                                    scan_scratch[_e7148_] = (_e7302_ + _e7301_);
                                                }
                                                workgroupBarrier();
                                                phi_13796_ = (_e7277_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_13796_ = u32();
                                            }
                                            let _e7307_ = phi_13796_;
                                            phi_13795_ = _e7307_;
                                            phi_19766_ = _e7185_;
                                            if !(_e7278_) {
                                                break;
                                            }
                                        }
                                        let _e7310_ = phi_19766_;
                                        if _e7310_ {
                                            break;
                                        }
                                        let _e7311_ = scan_scratch[0];
                                        let _e7312_ = bitcast<u32>(_e7311_);
                                        let _e7313_ = (_e7312_ & 2139095040u);
                                        if (_e7313_ == 2139095040u) {
                                            phi_13896_ = true;
                                        } else {
                                            phi_13896_ = (_e7313_ == 0u);
                                        }
                                        let _e7317_ = phi_13896_;
                                        let _e7320_ = scan_scratch[256];
                                        let _e7321_ = bitcast<u32>(_e7320_);
                                        let _e7322_ = (_e7321_ & 2139095040u);
                                        if (_e7322_ == 2139095040u) {
                                            phi_13914_ = true;
                                        } else {
                                            phi_13914_ = (_e7322_ == 0u);
                                        }
                                        let _e7326_ = phi_13914_;
                                        let _e7329_ = scan_scratch[512];
                                        let _e7330_ = bitcast<u32>(_e7329_);
                                        let _e7331_ = (_e7330_ & 2139095040u);
                                        if (_e7331_ == 2139095040u) {
                                            phi_13932_ = true;
                                        } else {
                                            phi_13932_ = (_e7331_ == 0u);
                                        }
                                        let _e7335_ = phi_13932_;
                                        let _e7338_ = scan_scratch[768];
                                        let _e7339_ = bitcast<u32>(_e7338_);
                                        let _e7340_ = (_e7339_ & 2139095040u);
                                        if (_e7340_ == 2139095040u) {
                                            phi_13950_ = true;
                                        } else {
                                            phi_13950_ = (_e7340_ == 0u);
                                        }
                                        let _e7344_ = phi_13950_;
                                        workgroupBarrier();
                                        if _e7226_ {
                                            let _e7348_ = (_e7231_ < _e101_);
                                            if _e7348_ {
                                                if _e7348_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7231_] = vec4<f32>(bitcast<f32>(select(_e7312_, 0u, _e7317_)), bitcast<f32>(select(_e7321_, 0u, _e7326_)), bitcast<f32>(select(_e7330_, 0u, _e7335_)), bitcast<f32>(select(_e7339_, 0u, _e7344_)));
                                            }
                                        }
                                        if _e279_ {
                                            let _e7351_ = (_e7094_ + 2u);
                                            let _e7353_ = local_95_;
                                            let _e7356_ = local_96_;
                                            let _e7359_ = local_97_;
                                            let _e7362_ = local_98_;
                                            let _e7364_ = bitcast<u32>(_e7353_.x);
                                            let _e7365_ = (_e7364_ & 2139095040u);
                                            if (_e7365_ == 2139095040u) {
                                                phi_13990_ = true;
                                            } else {
                                                phi_13990_ = (_e7365_ == 0u);
                                            }
                                            let _e7369_ = phi_13990_;
                                            let _e7372_ = bitcast<u32>(_e7356_.y);
                                            let _e7373_ = (_e7372_ & 2139095040u);
                                            if (_e7373_ == 2139095040u) {
                                                phi_14006_ = true;
                                            } else {
                                                phi_14006_ = (_e7373_ == 0u);
                                            }
                                            let _e7377_ = phi_14006_;
                                            let _e7380_ = bitcast<u32>(_e7359_.z);
                                            let _e7381_ = (_e7380_ & 2139095040u);
                                            if (_e7381_ == 2139095040u) {
                                                phi_14022_ = true;
                                            } else {
                                                phi_14022_ = (_e7381_ == 0u);
                                            }
                                            let _e7385_ = phi_14022_;
                                            let _e7388_ = bitcast<u32>(_e7362_.w);
                                            let _e7389_ = (_e7388_ & 2139095040u);
                                            if (_e7389_ == 2139095040u) {
                                                phi_14038_ = true;
                                            } else {
                                                phi_14038_ = (_e7389_ == 0u);
                                            }
                                            let _e7393_ = phi_14038_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e7364_, 0u, _e7369_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e7372_, 0u, _e7377_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7380_, 0u, _e7385_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7388_, 0u, _e7393_));
                                            workgroupBarrier();
                                            phi_14072_ = 128u;
                                            loop {
                                                let _e7397_ = phi_14072_;
                                                let _e7398_ = (_e7397_ > 0u);
                                                if _e7398_ {
                                                    if (_e7107_ < _e7397_) {
                                                        let _e7400_ = (_e7107_ + _e7397_);
                                                        if (_e7400_ < 1024u) {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7403_ = scan_scratch[_e7400_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7404_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e7404_ + _e7403_);
                                                        let _e7406_ = (256u + _e7400_);
                                                        if (_e7406_ < 1024u) {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7409_ = scan_scratch[_e7406_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7410_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e7410_ + _e7409_);
                                                        let _e7412_ = (512u + _e7400_);
                                                        if (_e7412_ < 1024u) {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7415_ = scan_scratch[_e7412_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7416_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7416_ + _e7415_);
                                                        let _e7418_ = (768u + _e7400_);
                                                        if (_e7418_ < 1024u) {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7421_ = scan_scratch[_e7418_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19788_ = true;
                                                            break;
                                                        }
                                                        let _e7422_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7422_ + _e7421_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14073_ = (_e7397_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14073_ = u32();
                                                }
                                                let _e7427_ = phi_14073_;
                                                phi_14072_ = _e7427_;
                                                phi_19788_ = _e7310_;
                                                if !(_e7398_) {
                                                    break;
                                                }
                                            }
                                            let _e7430_ = phi_19788_;
                                            if _e7430_ {
                                                break;
                                            }
                                            let _e7431_ = scan_scratch[0];
                                            let _e7432_ = bitcast<u32>(_e7431_);
                                            let _e7433_ = (_e7432_ & 2139095040u);
                                            if (_e7433_ == 2139095040u) {
                                                phi_14173_ = true;
                                            } else {
                                                phi_14173_ = (_e7433_ == 0u);
                                            }
                                            let _e7437_ = phi_14173_;
                                            let _e7440_ = scan_scratch[256];
                                            let _e7441_ = bitcast<u32>(_e7440_);
                                            let _e7442_ = (_e7441_ & 2139095040u);
                                            if (_e7442_ == 2139095040u) {
                                                phi_14191_ = true;
                                            } else {
                                                phi_14191_ = (_e7442_ == 0u);
                                            }
                                            let _e7446_ = phi_14191_;
                                            let _e7449_ = scan_scratch[512];
                                            let _e7450_ = bitcast<u32>(_e7449_);
                                            let _e7451_ = (_e7450_ & 2139095040u);
                                            if (_e7451_ == 2139095040u) {
                                                phi_14209_ = true;
                                            } else {
                                                phi_14209_ = (_e7451_ == 0u);
                                            }
                                            let _e7455_ = phi_14209_;
                                            let _e7458_ = scan_scratch[768];
                                            let _e7459_ = bitcast<u32>(_e7458_);
                                            let _e7460_ = (_e7459_ & 2139095040u);
                                            if (_e7460_ == 2139095040u) {
                                                phi_14227_ = true;
                                            } else {
                                                phi_14227_ = (_e7460_ == 0u);
                                            }
                                            let _e7464_ = phi_14227_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e7468_ = (_e7351_ < _e101_);
                                                if _e7468_ {
                                                    if _e7468_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7351_] = vec4<f32>(bitcast<f32>(select(_e7432_, 0u, _e7437_)), bitcast<f32>(select(_e7441_, 0u, _e7446_)), bitcast<f32>(select(_e7450_, 0u, _e7455_)), bitcast<f32>(select(_e7459_, 0u, _e7464_)));
                                                }
                                            }
                                            let _e7471_ = (_e7094_ + 3u);
                                            let _e7473_ = local_99_;
                                            let _e7476_ = local_100_;
                                            let _e7479_ = local_101_;
                                            let _e7482_ = local_102_;
                                            let _e7484_ = bitcast<u32>(_e7473_.x);
                                            let _e7485_ = (_e7484_ & 2139095040u);
                                            if (_e7485_ == 2139095040u) {
                                                phi_14264_ = true;
                                            } else {
                                                phi_14264_ = (_e7485_ == 0u);
                                            }
                                            let _e7489_ = phi_14264_;
                                            let _e7492_ = bitcast<u32>(_e7476_.y);
                                            let _e7493_ = (_e7492_ & 2139095040u);
                                            if (_e7493_ == 2139095040u) {
                                                phi_14280_ = true;
                                            } else {
                                                phi_14280_ = (_e7493_ == 0u);
                                            }
                                            let _e7497_ = phi_14280_;
                                            let _e7500_ = bitcast<u32>(_e7479_.z);
                                            let _e7501_ = (_e7500_ & 2139095040u);
                                            if (_e7501_ == 2139095040u) {
                                                phi_14296_ = true;
                                            } else {
                                                phi_14296_ = (_e7501_ == 0u);
                                            }
                                            let _e7505_ = phi_14296_;
                                            let _e7508_ = bitcast<u32>(_e7482_.w);
                                            let _e7509_ = (_e7508_ & 2139095040u);
                                            if (_e7509_ == 2139095040u) {
                                                phi_14312_ = true;
                                            } else {
                                                phi_14312_ = (_e7509_ == 0u);
                                            }
                                            let _e7513_ = phi_14312_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e7484_, 0u, _e7489_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e7492_, 0u, _e7497_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7500_, 0u, _e7505_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7508_, 0u, _e7513_));
                                            workgroupBarrier();
                                            phi_14346_ = 128u;
                                            loop {
                                                let _e7517_ = phi_14346_;
                                                let _e7518_ = (_e7517_ > 0u);
                                                if _e7518_ {
                                                    if (_e7107_ < _e7517_) {
                                                        let _e7520_ = (_e7107_ + _e7517_);
                                                        if (_e7520_ < 1024u) {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7523_ = scan_scratch[_e7520_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7524_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e7524_ + _e7523_);
                                                        let _e7526_ = (256u + _e7520_);
                                                        if (_e7526_ < 1024u) {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7529_ = scan_scratch[_e7526_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7530_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e7530_ + _e7529_);
                                                        let _e7532_ = (512u + _e7520_);
                                                        if (_e7532_ < 1024u) {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7535_ = scan_scratch[_e7532_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7536_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7536_ + _e7535_);
                                                        let _e7538_ = (768u + _e7520_);
                                                        if (_e7538_ < 1024u) {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7541_ = scan_scratch[_e7538_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19810_ = true;
                                                            break;
                                                        }
                                                        let _e7542_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7542_ + _e7541_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14347_ = (_e7517_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14347_ = u32();
                                                }
                                                let _e7547_ = phi_14347_;
                                                phi_14346_ = _e7547_;
                                                phi_19810_ = _e7430_;
                                                if !(_e7518_) {
                                                    break;
                                                }
                                            }
                                            let _e7550_ = phi_19810_;
                                            if _e7550_ {
                                                break;
                                            }
                                            let _e7551_ = scan_scratch[0];
                                            let _e7552_ = bitcast<u32>(_e7551_);
                                            let _e7553_ = (_e7552_ & 2139095040u);
                                            if (_e7553_ == 2139095040u) {
                                                phi_14447_ = true;
                                            } else {
                                                phi_14447_ = (_e7553_ == 0u);
                                            }
                                            let _e7557_ = phi_14447_;
                                            let _e7560_ = scan_scratch[256];
                                            let _e7561_ = bitcast<u32>(_e7560_);
                                            let _e7562_ = (_e7561_ & 2139095040u);
                                            if (_e7562_ == 2139095040u) {
                                                phi_14465_ = true;
                                            } else {
                                                phi_14465_ = (_e7562_ == 0u);
                                            }
                                            let _e7566_ = phi_14465_;
                                            let _e7569_ = scan_scratch[512];
                                            let _e7570_ = bitcast<u32>(_e7569_);
                                            let _e7571_ = (_e7570_ & 2139095040u);
                                            if (_e7571_ == 2139095040u) {
                                                phi_14483_ = true;
                                            } else {
                                                phi_14483_ = (_e7571_ == 0u);
                                            }
                                            let _e7575_ = phi_14483_;
                                            let _e7578_ = scan_scratch[768];
                                            let _e7579_ = bitcast<u32>(_e7578_);
                                            let _e7580_ = (_e7579_ & 2139095040u);
                                            if (_e7580_ == 2139095040u) {
                                                phi_14501_ = true;
                                            } else {
                                                phi_14501_ = (_e7580_ == 0u);
                                            }
                                            let _e7584_ = phi_14501_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e7588_ = (_e7471_ < _e101_);
                                                if _e7588_ {
                                                    if _e7588_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7471_] = vec4<f32>(bitcast<f32>(select(_e7552_, 0u, _e7557_)), bitcast<f32>(select(_e7561_, 0u, _e7566_)), bitcast<f32>(select(_e7570_, 0u, _e7575_)), bitcast<f32>(select(_e7579_, 0u, _e7584_)));
                                                }
                                            }
                                            let _e7591_ = (_e7094_ + 4u);
                                            let _e7593_ = local_103_;
                                            let _e7596_ = local_104_;
                                            let _e7599_ = local_105_;
                                            let _e7602_ = local_106_;
                                            let _e7604_ = bitcast<u32>(_e7593_.x);
                                            let _e7605_ = (_e7604_ & 2139095040u);
                                            if (_e7605_ == 2139095040u) {
                                                phi_14538_ = true;
                                            } else {
                                                phi_14538_ = (_e7605_ == 0u);
                                            }
                                            let _e7609_ = phi_14538_;
                                            let _e7612_ = bitcast<u32>(_e7596_.y);
                                            let _e7613_ = (_e7612_ & 2139095040u);
                                            if (_e7613_ == 2139095040u) {
                                                phi_14554_ = true;
                                            } else {
                                                phi_14554_ = (_e7613_ == 0u);
                                            }
                                            let _e7617_ = phi_14554_;
                                            let _e7620_ = bitcast<u32>(_e7599_.z);
                                            let _e7621_ = (_e7620_ & 2139095040u);
                                            if (_e7621_ == 2139095040u) {
                                                phi_14570_ = true;
                                            } else {
                                                phi_14570_ = (_e7621_ == 0u);
                                            }
                                            let _e7625_ = phi_14570_;
                                            let _e7628_ = bitcast<u32>(_e7602_.w);
                                            let _e7629_ = (_e7628_ & 2139095040u);
                                            if (_e7629_ == 2139095040u) {
                                                phi_14586_ = true;
                                            } else {
                                                phi_14586_ = (_e7629_ == 0u);
                                            }
                                            let _e7633_ = phi_14586_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e7604_, 0u, _e7609_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e7612_, 0u, _e7617_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7620_, 0u, _e7625_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7628_, 0u, _e7633_));
                                            workgroupBarrier();
                                            phi_14620_ = 128u;
                                            loop {
                                                let _e7637_ = phi_14620_;
                                                let _e7638_ = (_e7637_ > 0u);
                                                if _e7638_ {
                                                    if (_e7107_ < _e7637_) {
                                                        let _e7640_ = (_e7107_ + _e7637_);
                                                        if (_e7640_ < 1024u) {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7643_ = scan_scratch[_e7640_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7644_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e7644_ + _e7643_);
                                                        let _e7646_ = (256u + _e7640_);
                                                        if (_e7646_ < 1024u) {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7649_ = scan_scratch[_e7646_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7650_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e7650_ + _e7649_);
                                                        let _e7652_ = (512u + _e7640_);
                                                        if (_e7652_ < 1024u) {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7655_ = scan_scratch[_e7652_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7656_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7656_ + _e7655_);
                                                        let _e7658_ = (768u + _e7640_);
                                                        if (_e7658_ < 1024u) {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7661_ = scan_scratch[_e7658_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19832_ = true;
                                                            break;
                                                        }
                                                        let _e7662_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7662_ + _e7661_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14621_ = (_e7637_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14621_ = u32();
                                                }
                                                let _e7667_ = phi_14621_;
                                                phi_14620_ = _e7667_;
                                                phi_19832_ = _e7550_;
                                                if !(_e7638_) {
                                                    break;
                                                }
                                            }
                                            let _e7670_ = phi_19832_;
                                            if _e7670_ {
                                                break;
                                            }
                                            let _e7671_ = scan_scratch[0];
                                            let _e7672_ = bitcast<u32>(_e7671_);
                                            let _e7673_ = (_e7672_ & 2139095040u);
                                            if (_e7673_ == 2139095040u) {
                                                phi_14721_ = true;
                                            } else {
                                                phi_14721_ = (_e7673_ == 0u);
                                            }
                                            let _e7677_ = phi_14721_;
                                            let _e7680_ = scan_scratch[256];
                                            let _e7681_ = bitcast<u32>(_e7680_);
                                            let _e7682_ = (_e7681_ & 2139095040u);
                                            if (_e7682_ == 2139095040u) {
                                                phi_14739_ = true;
                                            } else {
                                                phi_14739_ = (_e7682_ == 0u);
                                            }
                                            let _e7686_ = phi_14739_;
                                            let _e7689_ = scan_scratch[512];
                                            let _e7690_ = bitcast<u32>(_e7689_);
                                            let _e7691_ = (_e7690_ & 2139095040u);
                                            if (_e7691_ == 2139095040u) {
                                                phi_14757_ = true;
                                            } else {
                                                phi_14757_ = (_e7691_ == 0u);
                                            }
                                            let _e7695_ = phi_14757_;
                                            let _e7698_ = scan_scratch[768];
                                            let _e7699_ = bitcast<u32>(_e7698_);
                                            let _e7700_ = (_e7699_ & 2139095040u);
                                            if (_e7700_ == 2139095040u) {
                                                phi_14775_ = true;
                                            } else {
                                                phi_14775_ = (_e7700_ == 0u);
                                            }
                                            let _e7704_ = phi_14775_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e7708_ = (_e7591_ < _e101_);
                                                if _e7708_ {
                                                    if _e7708_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7591_] = vec4<f32>(bitcast<f32>(select(_e7672_, 0u, _e7677_)), bitcast<f32>(select(_e7681_, 0u, _e7686_)), bitcast<f32>(select(_e7690_, 0u, _e7695_)), bitcast<f32>(select(_e7699_, 0u, _e7704_)));
                                                }
                                            }
                                            phi_19866_ = _e7670_;
                                        } else {
                                            phi_19866_ = _e7310_;
                                        }
                                        let _e7712_ = phi_19866_;
                                        if (_e282_ != 2u) {
                                            let _e7714_ = (_e7094_ + 5u);
                                            let _e7719_ = bitcast<u32>(_e4143_.x);
                                            let _e7720_ = (_e7719_ & 2139095040u);
                                            if (_e7720_ == 2139095040u) {
                                                phi_14816_ = true;
                                            } else {
                                                phi_14816_ = (_e7720_ == 0u);
                                            }
                                            let _e7724_ = phi_14816_;
                                            let _e7727_ = bitcast<u32>(_e4143_.y);
                                            let _e7728_ = (_e7727_ & 2139095040u);
                                            if (_e7728_ == 2139095040u) {
                                                phi_14832_ = true;
                                            } else {
                                                phi_14832_ = (_e7728_ == 0u);
                                            }
                                            let _e7732_ = phi_14832_;
                                            let _e7735_ = bitcast<u32>(_e4143_.z);
                                            let _e7736_ = (_e7735_ & 2139095040u);
                                            if (_e7736_ == 2139095040u) {
                                                phi_14848_ = true;
                                            } else {
                                                phi_14848_ = (_e7736_ == 0u);
                                            }
                                            let _e7740_ = phi_14848_;
                                            let _e7743_ = bitcast<u32>(_e4143_.w);
                                            let _e7744_ = (_e7743_ & 2139095040u);
                                            if (_e7744_ == 2139095040u) {
                                                phi_14864_ = true;
                                            } else {
                                                phi_14864_ = (_e7744_ == 0u);
                                            }
                                            let _e7748_ = phi_14864_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e7719_, 0u, _e7724_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e7727_, 0u, _e7732_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7735_, 0u, _e7740_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7743_, 0u, _e7748_));
                                            workgroupBarrier();
                                            phi_14898_ = 128u;
                                            loop {
                                                let _e7752_ = phi_14898_;
                                                let _e7753_ = (_e7752_ > 0u);
                                                if _e7753_ {
                                                    if (_e7107_ < _e7752_) {
                                                        let _e7755_ = (_e7107_ + _e7752_);
                                                        if (_e7755_ < 1024u) {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7758_ = scan_scratch[_e7755_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7759_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e7759_ + _e7758_);
                                                        let _e7761_ = (256u + _e7755_);
                                                        if (_e7761_ < 1024u) {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7764_ = scan_scratch[_e7761_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7765_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e7765_ + _e7764_);
                                                        let _e7767_ = (512u + _e7755_);
                                                        if (_e7767_ < 1024u) {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7770_ = scan_scratch[_e7767_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7771_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7771_ + _e7770_);
                                                        let _e7773_ = (768u + _e7755_);
                                                        if (_e7773_ < 1024u) {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7776_ = scan_scratch[_e7773_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19854_ = true;
                                                            break;
                                                        }
                                                        let _e7777_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7777_ + _e7776_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14899_ = (_e7752_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14899_ = u32();
                                                }
                                                let _e7782_ = phi_14899_;
                                                phi_14898_ = _e7782_;
                                                phi_19854_ = _e7712_;
                                                if !(_e7753_) {
                                                    break;
                                                }
                                            }
                                            let _e7785_ = phi_19854_;
                                            if _e7785_ {
                                                break;
                                            }
                                            let _e7786_ = scan_scratch[0];
                                            let _e7787_ = bitcast<u32>(_e7786_);
                                            let _e7788_ = (_e7787_ & 2139095040u);
                                            if (_e7788_ == 2139095040u) {
                                                phi_14999_ = true;
                                            } else {
                                                phi_14999_ = (_e7788_ == 0u);
                                            }
                                            let _e7792_ = phi_14999_;
                                            let _e7795_ = scan_scratch[256];
                                            let _e7796_ = bitcast<u32>(_e7795_);
                                            let _e7797_ = (_e7796_ & 2139095040u);
                                            if (_e7797_ == 2139095040u) {
                                                phi_15017_ = true;
                                            } else {
                                                phi_15017_ = (_e7797_ == 0u);
                                            }
                                            let _e7801_ = phi_15017_;
                                            let _e7804_ = scan_scratch[512];
                                            let _e7805_ = bitcast<u32>(_e7804_);
                                            let _e7806_ = (_e7805_ & 2139095040u);
                                            if (_e7806_ == 2139095040u) {
                                                phi_15035_ = true;
                                            } else {
                                                phi_15035_ = (_e7806_ == 0u);
                                            }
                                            let _e7810_ = phi_15035_;
                                            let _e7813_ = scan_scratch[768];
                                            let _e7814_ = bitcast<u32>(_e7813_);
                                            let _e7815_ = (_e7814_ & 2139095040u);
                                            if (_e7815_ == 2139095040u) {
                                                phi_15053_ = true;
                                            } else {
                                                phi_15053_ = (_e7815_ == 0u);
                                            }
                                            let _e7819_ = phi_15053_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e7823_ = (_e7714_ < _e101_);
                                                if _e7823_ {
                                                    if _e7823_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7714_] = vec4<f32>(bitcast<f32>(select(_e7787_, 0u, _e7792_)), bitcast<f32>(select(_e7796_, 0u, _e7801_)), bitcast<f32>(select(_e7805_, 0u, _e7810_)), bitcast<f32>(select(_e7814_, 0u, _e7819_)));
                                                }
                                            }
                                            let _e7826_ = (_e7094_ + 6u);
                                            let _e7831_ = bitcast<u32>(_e4141_.x);
                                            let _e7832_ = (_e7831_ & 2139095040u);
                                            if (_e7832_ == 2139095040u) {
                                                phi_15090_ = true;
                                            } else {
                                                phi_15090_ = (_e7832_ == 0u);
                                            }
                                            let _e7836_ = phi_15090_;
                                            let _e7839_ = bitcast<u32>(_e4141_.y);
                                            let _e7840_ = (_e7839_ & 2139095040u);
                                            if (_e7840_ == 2139095040u) {
                                                phi_15106_ = true;
                                            } else {
                                                phi_15106_ = (_e7840_ == 0u);
                                            }
                                            let _e7844_ = phi_15106_;
                                            let _e7847_ = bitcast<u32>(_e4141_.z);
                                            let _e7848_ = (_e7847_ & 2139095040u);
                                            if (_e7848_ == 2139095040u) {
                                                phi_15122_ = true;
                                            } else {
                                                phi_15122_ = (_e7848_ == 0u);
                                            }
                                            let _e7852_ = phi_15122_;
                                            let _e7855_ = bitcast<u32>(_e4141_.w);
                                            let _e7856_ = (_e7855_ & 2139095040u);
                                            if (_e7856_ == 2139095040u) {
                                                phi_15138_ = true;
                                            } else {
                                                phi_15138_ = (_e7856_ == 0u);
                                            }
                                            let _e7860_ = phi_15138_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e7831_, 0u, _e7836_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e7839_, 0u, _e7844_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7847_, 0u, _e7852_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7855_, 0u, _e7860_));
                                            workgroupBarrier();
                                            phi_15172_ = 128u;
                                            loop {
                                                let _e7864_ = phi_15172_;
                                                let _e7865_ = (_e7864_ > 0u);
                                                if _e7865_ {
                                                    if (_e7107_ < _e7864_) {
                                                        let _e7867_ = (_e7107_ + _e7864_);
                                                        if (_e7867_ < 1024u) {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7870_ = scan_scratch[_e7867_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7871_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e7871_ + _e7870_);
                                                        let _e7873_ = (256u + _e7867_);
                                                        if (_e7873_ < 1024u) {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7876_ = scan_scratch[_e7873_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7877_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e7877_ + _e7876_);
                                                        let _e7879_ = (512u + _e7867_);
                                                        if (_e7879_ < 1024u) {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7882_ = scan_scratch[_e7879_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7883_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7883_ + _e7882_);
                                                        let _e7885_ = (768u + _e7867_);
                                                        if (_e7885_ < 1024u) {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7888_ = scan_scratch[_e7885_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19877_ = true;
                                                            break;
                                                        }
                                                        let _e7889_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e7889_ + _e7888_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15173_ = (_e7864_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15173_ = u32();
                                                }
                                                let _e7894_ = phi_15173_;
                                                phi_15172_ = _e7894_;
                                                phi_19877_ = _e7785_;
                                                if !(_e7865_) {
                                                    break;
                                                }
                                            }
                                            let _e7897_ = phi_19877_;
                                            if _e7897_ {
                                                break;
                                            }
                                            let _e7898_ = scan_scratch[0];
                                            let _e7899_ = bitcast<u32>(_e7898_);
                                            let _e7900_ = (_e7899_ & 2139095040u);
                                            if (_e7900_ == 2139095040u) {
                                                phi_15273_ = true;
                                            } else {
                                                phi_15273_ = (_e7900_ == 0u);
                                            }
                                            let _e7904_ = phi_15273_;
                                            let _e7907_ = scan_scratch[256];
                                            let _e7908_ = bitcast<u32>(_e7907_);
                                            let _e7909_ = (_e7908_ & 2139095040u);
                                            if (_e7909_ == 2139095040u) {
                                                phi_15291_ = true;
                                            } else {
                                                phi_15291_ = (_e7909_ == 0u);
                                            }
                                            let _e7913_ = phi_15291_;
                                            let _e7916_ = scan_scratch[512];
                                            let _e7917_ = bitcast<u32>(_e7916_);
                                            let _e7918_ = (_e7917_ & 2139095040u);
                                            if (_e7918_ == 2139095040u) {
                                                phi_15309_ = true;
                                            } else {
                                                phi_15309_ = (_e7918_ == 0u);
                                            }
                                            let _e7922_ = phi_15309_;
                                            let _e7925_ = scan_scratch[768];
                                            let _e7926_ = bitcast<u32>(_e7925_);
                                            let _e7927_ = (_e7926_ & 2139095040u);
                                            if (_e7927_ == 2139095040u) {
                                                phi_15327_ = true;
                                            } else {
                                                phi_15327_ = (_e7927_ == 0u);
                                            }
                                            let _e7931_ = phi_15327_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e7935_ = (_e7826_ < _e101_);
                                                if _e7935_ {
                                                    if _e7935_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7826_] = vec4<f32>(bitcast<f32>(select(_e7899_, 0u, _e7904_)), bitcast<f32>(select(_e7908_, 0u, _e7913_)), bitcast<f32>(select(_e7917_, 0u, _e7922_)), bitcast<f32>(select(_e7926_, 0u, _e7931_)));
                                                }
                                            }
                                            let _e7938_ = (_e7094_ + 7u);
                                            let _e7943_ = bitcast<u32>(_e4139_.x);
                                            let _e7944_ = (_e7943_ & 2139095040u);
                                            if (_e7944_ == 2139095040u) {
                                                phi_15364_ = true;
                                            } else {
                                                phi_15364_ = (_e7944_ == 0u);
                                            }
                                            let _e7948_ = phi_15364_;
                                            let _e7951_ = bitcast<u32>(_e4139_.y);
                                            let _e7952_ = (_e7951_ & 2139095040u);
                                            if (_e7952_ == 2139095040u) {
                                                phi_15380_ = true;
                                            } else {
                                                phi_15380_ = (_e7952_ == 0u);
                                            }
                                            let _e7956_ = phi_15380_;
                                            let _e7959_ = bitcast<u32>(_e4139_.z);
                                            let _e7960_ = (_e7959_ & 2139095040u);
                                            if (_e7960_ == 2139095040u) {
                                                phi_15396_ = true;
                                            } else {
                                                phi_15396_ = (_e7960_ == 0u);
                                            }
                                            let _e7964_ = phi_15396_;
                                            let _e7967_ = bitcast<u32>(_e4139_.w);
                                            let _e7968_ = (_e7967_ & 2139095040u);
                                            if (_e7968_ == 2139095040u) {
                                                phi_15412_ = true;
                                            } else {
                                                phi_15412_ = (_e7968_ == 0u);
                                            }
                                            let _e7972_ = phi_15412_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e7943_, 0u, _e7948_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e7951_, 0u, _e7956_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e7959_, 0u, _e7964_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e7967_, 0u, _e7972_));
                                            workgroupBarrier();
                                            phi_15446_ = 128u;
                                            loop {
                                                let _e7976_ = phi_15446_;
                                                let _e7977_ = (_e7976_ > 0u);
                                                if _e7977_ {
                                                    if (_e7107_ < _e7976_) {
                                                        let _e7979_ = (_e7107_ + _e7976_);
                                                        if (_e7979_ < 1024u) {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e7982_ = scan_scratch[_e7979_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e7983_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e7983_ + _e7982_);
                                                        let _e7985_ = (256u + _e7979_);
                                                        if (_e7985_ < 1024u) {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e7988_ = scan_scratch[_e7985_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e7989_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e7989_ + _e7988_);
                                                        let _e7991_ = (512u + _e7979_);
                                                        if (_e7991_ < 1024u) {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e7994_ = scan_scratch[_e7991_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e7995_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e7995_ + _e7994_);
                                                        let _e7997_ = (768u + _e7979_);
                                                        if (_e7997_ < 1024u) {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e8000_ = scan_scratch[_e7997_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19899_ = true;
                                                            break;
                                                        }
                                                        let _e8001_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8001_ + _e8000_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15447_ = (_e7976_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15447_ = u32();
                                                }
                                                let _e8006_ = phi_15447_;
                                                phi_15446_ = _e8006_;
                                                phi_19899_ = _e7897_;
                                                if !(_e7977_) {
                                                    break;
                                                }
                                            }
                                            let _e8009_ = phi_19899_;
                                            if _e8009_ {
                                                break;
                                            }
                                            let _e8010_ = scan_scratch[0];
                                            let _e8011_ = bitcast<u32>(_e8010_);
                                            let _e8012_ = (_e8011_ & 2139095040u);
                                            if (_e8012_ == 2139095040u) {
                                                phi_15547_ = true;
                                            } else {
                                                phi_15547_ = (_e8012_ == 0u);
                                            }
                                            let _e8016_ = phi_15547_;
                                            let _e8019_ = scan_scratch[256];
                                            let _e8020_ = bitcast<u32>(_e8019_);
                                            let _e8021_ = (_e8020_ & 2139095040u);
                                            if (_e8021_ == 2139095040u) {
                                                phi_15565_ = true;
                                            } else {
                                                phi_15565_ = (_e8021_ == 0u);
                                            }
                                            let _e8025_ = phi_15565_;
                                            let _e8028_ = scan_scratch[512];
                                            let _e8029_ = bitcast<u32>(_e8028_);
                                            let _e8030_ = (_e8029_ & 2139095040u);
                                            if (_e8030_ == 2139095040u) {
                                                phi_15583_ = true;
                                            } else {
                                                phi_15583_ = (_e8030_ == 0u);
                                            }
                                            let _e8034_ = phi_15583_;
                                            let _e8037_ = scan_scratch[768];
                                            let _e8038_ = bitcast<u32>(_e8037_);
                                            let _e8039_ = (_e8038_ & 2139095040u);
                                            if (_e8039_ == 2139095040u) {
                                                phi_15601_ = true;
                                            } else {
                                                phi_15601_ = (_e8039_ == 0u);
                                            }
                                            let _e8043_ = phi_15601_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8047_ = (_e7938_ < _e101_);
                                                if _e8047_ {
                                                    if _e8047_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7938_] = vec4<f32>(bitcast<f32>(select(_e8011_, 0u, _e8016_)), bitcast<f32>(select(_e8020_, 0u, _e8025_)), bitcast<f32>(select(_e8029_, 0u, _e8034_)), bitcast<f32>(select(_e8038_, 0u, _e8043_)));
                                                }
                                            }
                                            let _e8051_ = (_e7094_ + 8u);
                                            let _e8056_ = bitcast<u32>(_e4147_[0].x);
                                            let _e8057_ = (_e8056_ & 2139095040u);
                                            if (_e8057_ == 2139095040u) {
                                                phi_15639_ = true;
                                            } else {
                                                phi_15639_ = (_e8057_ == 0u);
                                            }
                                            let _e8061_ = phi_15639_;
                                            let _e8064_ = bitcast<u32>(_e4147_[0].y);
                                            let _e8065_ = (_e8064_ & 2139095040u);
                                            if (_e8065_ == 2139095040u) {
                                                phi_15655_ = true;
                                            } else {
                                                phi_15655_ = (_e8065_ == 0u);
                                            }
                                            let _e8069_ = phi_15655_;
                                            let _e8072_ = bitcast<u32>(_e4147_[0].z);
                                            let _e8073_ = (_e8072_ & 2139095040u);
                                            if (_e8073_ == 2139095040u) {
                                                phi_15671_ = true;
                                            } else {
                                                phi_15671_ = (_e8073_ == 0u);
                                            }
                                            let _e8077_ = phi_15671_;
                                            let _e8080_ = bitcast<u32>(_e4147_[0].w);
                                            let _e8081_ = (_e8080_ & 2139095040u);
                                            if (_e8081_ == 2139095040u) {
                                                phi_15687_ = true;
                                            } else {
                                                phi_15687_ = (_e8081_ == 0u);
                                            }
                                            let _e8085_ = phi_15687_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8056_, 0u, _e8061_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8064_, 0u, _e8069_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8072_, 0u, _e8077_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8080_, 0u, _e8085_));
                                            workgroupBarrier();
                                            phi_15721_ = 128u;
                                            loop {
                                                let _e8089_ = phi_15721_;
                                                let _e8090_ = (_e8089_ > 0u);
                                                if _e8090_ {
                                                    if (_e7107_ < _e8089_) {
                                                        let _e8092_ = (_e7107_ + _e8089_);
                                                        if (_e8092_ < 1024u) {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8095_ = scan_scratch[_e8092_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8096_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8096_ + _e8095_);
                                                        let _e8098_ = (256u + _e8092_);
                                                        if (_e8098_ < 1024u) {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8101_ = scan_scratch[_e8098_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8102_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8102_ + _e8101_);
                                                        let _e8104_ = (512u + _e8092_);
                                                        if (_e8104_ < 1024u) {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8107_ = scan_scratch[_e8104_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8108_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8108_ + _e8107_);
                                                        let _e8110_ = (768u + _e8092_);
                                                        if (_e8110_ < 1024u) {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8113_ = scan_scratch[_e8110_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19921_ = true;
                                                            break;
                                                        }
                                                        let _e8114_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8114_ + _e8113_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15722_ = (_e8089_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15722_ = u32();
                                                }
                                                let _e8119_ = phi_15722_;
                                                phi_15721_ = _e8119_;
                                                phi_19921_ = _e8009_;
                                                if !(_e8090_) {
                                                    break;
                                                }
                                            }
                                            let _e8122_ = phi_19921_;
                                            if _e8122_ {
                                                break;
                                            }
                                            let _e8123_ = scan_scratch[0];
                                            let _e8124_ = bitcast<u32>(_e8123_);
                                            let _e8125_ = (_e8124_ & 2139095040u);
                                            if (_e8125_ == 2139095040u) {
                                                phi_15822_ = true;
                                            } else {
                                                phi_15822_ = (_e8125_ == 0u);
                                            }
                                            let _e8129_ = phi_15822_;
                                            let _e8132_ = scan_scratch[256];
                                            let _e8133_ = bitcast<u32>(_e8132_);
                                            let _e8134_ = (_e8133_ & 2139095040u);
                                            if (_e8134_ == 2139095040u) {
                                                phi_15840_ = true;
                                            } else {
                                                phi_15840_ = (_e8134_ == 0u);
                                            }
                                            let _e8138_ = phi_15840_;
                                            let _e8141_ = scan_scratch[512];
                                            let _e8142_ = bitcast<u32>(_e8141_);
                                            let _e8143_ = (_e8142_ & 2139095040u);
                                            if (_e8143_ == 2139095040u) {
                                                phi_15858_ = true;
                                            } else {
                                                phi_15858_ = (_e8143_ == 0u);
                                            }
                                            let _e8147_ = phi_15858_;
                                            let _e8150_ = scan_scratch[768];
                                            let _e8151_ = bitcast<u32>(_e8150_);
                                            let _e8152_ = (_e8151_ & 2139095040u);
                                            if (_e8152_ == 2139095040u) {
                                                phi_15876_ = true;
                                            } else {
                                                phi_15876_ = (_e8152_ == 0u);
                                            }
                                            let _e8156_ = phi_15876_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8160_ = (_e8051_ < _e101_);
                                                if _e8160_ {
                                                    if _e8160_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8051_] = vec4<f32>(bitcast<f32>(select(_e8124_, 0u, _e8129_)), bitcast<f32>(select(_e8133_, 0u, _e8138_)), bitcast<f32>(select(_e8142_, 0u, _e8147_)), bitcast<f32>(select(_e8151_, 0u, _e8156_)));
                                                }
                                            }
                                            let _e8164_ = (_e7094_ + 9u);
                                            let _e8169_ = bitcast<u32>(_e4147_[1].x);
                                            let _e8170_ = (_e8169_ & 2139095040u);
                                            if (_e8170_ == 2139095040u) {
                                                phi_15914_ = true;
                                            } else {
                                                phi_15914_ = (_e8170_ == 0u);
                                            }
                                            let _e8174_ = phi_15914_;
                                            let _e8177_ = bitcast<u32>(_e4147_[1].y);
                                            let _e8178_ = (_e8177_ & 2139095040u);
                                            if (_e8178_ == 2139095040u) {
                                                phi_15930_ = true;
                                            } else {
                                                phi_15930_ = (_e8178_ == 0u);
                                            }
                                            let _e8182_ = phi_15930_;
                                            let _e8185_ = bitcast<u32>(_e4147_[1].z);
                                            let _e8186_ = (_e8185_ & 2139095040u);
                                            if (_e8186_ == 2139095040u) {
                                                phi_15946_ = true;
                                            } else {
                                                phi_15946_ = (_e8186_ == 0u);
                                            }
                                            let _e8190_ = phi_15946_;
                                            let _e8193_ = bitcast<u32>(_e4147_[1].w);
                                            let _e8194_ = (_e8193_ & 2139095040u);
                                            if (_e8194_ == 2139095040u) {
                                                phi_15962_ = true;
                                            } else {
                                                phi_15962_ = (_e8194_ == 0u);
                                            }
                                            let _e8198_ = phi_15962_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8169_, 0u, _e8174_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8177_, 0u, _e8182_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8185_, 0u, _e8190_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8193_, 0u, _e8198_));
                                            workgroupBarrier();
                                            phi_15996_ = 128u;
                                            loop {
                                                let _e8202_ = phi_15996_;
                                                let _e8203_ = (_e8202_ > 0u);
                                                if _e8203_ {
                                                    if (_e7107_ < _e8202_) {
                                                        let _e8205_ = (_e7107_ + _e8202_);
                                                        if (_e8205_ < 1024u) {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8208_ = scan_scratch[_e8205_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8209_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8209_ + _e8208_);
                                                        let _e8211_ = (256u + _e8205_);
                                                        if (_e8211_ < 1024u) {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8214_ = scan_scratch[_e8211_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8215_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8215_ + _e8214_);
                                                        let _e8217_ = (512u + _e8205_);
                                                        if (_e8217_ < 1024u) {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8220_ = scan_scratch[_e8217_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8221_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8221_ + _e8220_);
                                                        let _e8223_ = (768u + _e8205_);
                                                        if (_e8223_ < 1024u) {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8226_ = scan_scratch[_e8223_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19943_ = true;
                                                            break;
                                                        }
                                                        let _e8227_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8227_ + _e8226_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15997_ = (_e8202_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15997_ = u32();
                                                }
                                                let _e8232_ = phi_15997_;
                                                phi_15996_ = _e8232_;
                                                phi_19943_ = _e8122_;
                                                if !(_e8203_) {
                                                    break;
                                                }
                                            }
                                            let _e8235_ = phi_19943_;
                                            if _e8235_ {
                                                break;
                                            }
                                            let _e8236_ = scan_scratch[0];
                                            let _e8237_ = bitcast<u32>(_e8236_);
                                            let _e8238_ = (_e8237_ & 2139095040u);
                                            if (_e8238_ == 2139095040u) {
                                                phi_16097_ = true;
                                            } else {
                                                phi_16097_ = (_e8238_ == 0u);
                                            }
                                            let _e8242_ = phi_16097_;
                                            let _e8245_ = scan_scratch[256];
                                            let _e8246_ = bitcast<u32>(_e8245_);
                                            let _e8247_ = (_e8246_ & 2139095040u);
                                            if (_e8247_ == 2139095040u) {
                                                phi_16115_ = true;
                                            } else {
                                                phi_16115_ = (_e8247_ == 0u);
                                            }
                                            let _e8251_ = phi_16115_;
                                            let _e8254_ = scan_scratch[512];
                                            let _e8255_ = bitcast<u32>(_e8254_);
                                            let _e8256_ = (_e8255_ & 2139095040u);
                                            if (_e8256_ == 2139095040u) {
                                                phi_16133_ = true;
                                            } else {
                                                phi_16133_ = (_e8256_ == 0u);
                                            }
                                            let _e8260_ = phi_16133_;
                                            let _e8263_ = scan_scratch[768];
                                            let _e8264_ = bitcast<u32>(_e8263_);
                                            let _e8265_ = (_e8264_ & 2139095040u);
                                            if (_e8265_ == 2139095040u) {
                                                phi_16151_ = true;
                                            } else {
                                                phi_16151_ = (_e8265_ == 0u);
                                            }
                                            let _e8269_ = phi_16151_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8273_ = (_e8164_ < _e101_);
                                                if _e8273_ {
                                                    if _e8273_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8164_] = vec4<f32>(bitcast<f32>(select(_e8237_, 0u, _e8242_)), bitcast<f32>(select(_e8246_, 0u, _e8251_)), bitcast<f32>(select(_e8255_, 0u, _e8260_)), bitcast<f32>(select(_e8264_, 0u, _e8269_)));
                                                }
                                            }
                                            let _e8277_ = (_e7094_ + 10u);
                                            let _e8282_ = bitcast<u32>(_e4147_[2].x);
                                            let _e8283_ = (_e8282_ & 2139095040u);
                                            if (_e8283_ == 2139095040u) {
                                                phi_16189_ = true;
                                            } else {
                                                phi_16189_ = (_e8283_ == 0u);
                                            }
                                            let _e8287_ = phi_16189_;
                                            let _e8290_ = bitcast<u32>(_e4147_[2].y);
                                            let _e8291_ = (_e8290_ & 2139095040u);
                                            if (_e8291_ == 2139095040u) {
                                                phi_16205_ = true;
                                            } else {
                                                phi_16205_ = (_e8291_ == 0u);
                                            }
                                            let _e8295_ = phi_16205_;
                                            let _e8298_ = bitcast<u32>(_e4147_[2].z);
                                            let _e8299_ = (_e8298_ & 2139095040u);
                                            if (_e8299_ == 2139095040u) {
                                                phi_16221_ = true;
                                            } else {
                                                phi_16221_ = (_e8299_ == 0u);
                                            }
                                            let _e8303_ = phi_16221_;
                                            let _e8306_ = bitcast<u32>(_e4147_[2].w);
                                            let _e8307_ = (_e8306_ & 2139095040u);
                                            if (_e8307_ == 2139095040u) {
                                                phi_16237_ = true;
                                            } else {
                                                phi_16237_ = (_e8307_ == 0u);
                                            }
                                            let _e8311_ = phi_16237_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8282_, 0u, _e8287_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8290_, 0u, _e8295_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8298_, 0u, _e8303_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8306_, 0u, _e8311_));
                                            workgroupBarrier();
                                            phi_16271_ = 128u;
                                            loop {
                                                let _e8315_ = phi_16271_;
                                                let _e8316_ = (_e8315_ > 0u);
                                                if _e8316_ {
                                                    if (_e7107_ < _e8315_) {
                                                        let _e8318_ = (_e7107_ + _e8315_);
                                                        if (_e8318_ < 1024u) {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8321_ = scan_scratch[_e8318_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8322_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8322_ + _e8321_);
                                                        let _e8324_ = (256u + _e8318_);
                                                        if (_e8324_ < 1024u) {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8327_ = scan_scratch[_e8324_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8328_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8328_ + _e8327_);
                                                        let _e8330_ = (512u + _e8318_);
                                                        if (_e8330_ < 1024u) {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8333_ = scan_scratch[_e8330_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8334_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8334_ + _e8333_);
                                                        let _e8336_ = (768u + _e8318_);
                                                        if (_e8336_ < 1024u) {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8339_ = scan_scratch[_e8336_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19965_ = true;
                                                            break;
                                                        }
                                                        let _e8340_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8340_ + _e8339_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16272_ = (_e8315_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16272_ = u32();
                                                }
                                                let _e8345_ = phi_16272_;
                                                phi_16271_ = _e8345_;
                                                phi_19965_ = _e8235_;
                                                if !(_e8316_) {
                                                    break;
                                                }
                                            }
                                            let _e8348_ = phi_19965_;
                                            if _e8348_ {
                                                break;
                                            }
                                            let _e8349_ = scan_scratch[0];
                                            let _e8350_ = bitcast<u32>(_e8349_);
                                            let _e8351_ = (_e8350_ & 2139095040u);
                                            if (_e8351_ == 2139095040u) {
                                                phi_16372_ = true;
                                            } else {
                                                phi_16372_ = (_e8351_ == 0u);
                                            }
                                            let _e8355_ = phi_16372_;
                                            let _e8358_ = scan_scratch[256];
                                            let _e8359_ = bitcast<u32>(_e8358_);
                                            let _e8360_ = (_e8359_ & 2139095040u);
                                            if (_e8360_ == 2139095040u) {
                                                phi_16390_ = true;
                                            } else {
                                                phi_16390_ = (_e8360_ == 0u);
                                            }
                                            let _e8364_ = phi_16390_;
                                            let _e8367_ = scan_scratch[512];
                                            let _e8368_ = bitcast<u32>(_e8367_);
                                            let _e8369_ = (_e8368_ & 2139095040u);
                                            if (_e8369_ == 2139095040u) {
                                                phi_16408_ = true;
                                            } else {
                                                phi_16408_ = (_e8369_ == 0u);
                                            }
                                            let _e8373_ = phi_16408_;
                                            let _e8376_ = scan_scratch[768];
                                            let _e8377_ = bitcast<u32>(_e8376_);
                                            let _e8378_ = (_e8377_ & 2139095040u);
                                            if (_e8378_ == 2139095040u) {
                                                phi_16426_ = true;
                                            } else {
                                                phi_16426_ = (_e8378_ == 0u);
                                            }
                                            let _e8382_ = phi_16426_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8386_ = (_e8277_ < _e101_);
                                                if _e8386_ {
                                                    if _e8386_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8277_] = vec4<f32>(bitcast<f32>(select(_e8350_, 0u, _e8355_)), bitcast<f32>(select(_e8359_, 0u, _e8364_)), bitcast<f32>(select(_e8368_, 0u, _e8373_)), bitcast<f32>(select(_e8377_, 0u, _e8382_)));
                                                }
                                            }
                                            let _e8390_ = (_e7094_ + 11u);
                                            let _e8395_ = bitcast<u32>(_e4147_[3].x);
                                            let _e8396_ = (_e8395_ & 2139095040u);
                                            if (_e8396_ == 2139095040u) {
                                                phi_16464_ = true;
                                            } else {
                                                phi_16464_ = (_e8396_ == 0u);
                                            }
                                            let _e8400_ = phi_16464_;
                                            let _e8403_ = bitcast<u32>(_e4147_[3].y);
                                            let _e8404_ = (_e8403_ & 2139095040u);
                                            if (_e8404_ == 2139095040u) {
                                                phi_16480_ = true;
                                            } else {
                                                phi_16480_ = (_e8404_ == 0u);
                                            }
                                            let _e8408_ = phi_16480_;
                                            let _e8411_ = bitcast<u32>(_e4147_[3].z);
                                            let _e8412_ = (_e8411_ & 2139095040u);
                                            if (_e8412_ == 2139095040u) {
                                                phi_16496_ = true;
                                            } else {
                                                phi_16496_ = (_e8412_ == 0u);
                                            }
                                            let _e8416_ = phi_16496_;
                                            let _e8419_ = bitcast<u32>(_e4147_[3].w);
                                            let _e8420_ = (_e8419_ & 2139095040u);
                                            if (_e8420_ == 2139095040u) {
                                                phi_16512_ = true;
                                            } else {
                                                phi_16512_ = (_e8420_ == 0u);
                                            }
                                            let _e8424_ = phi_16512_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8395_, 0u, _e8400_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8403_, 0u, _e8408_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8411_, 0u, _e8416_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8419_, 0u, _e8424_));
                                            workgroupBarrier();
                                            phi_16546_ = 128u;
                                            loop {
                                                let _e8428_ = phi_16546_;
                                                let _e8429_ = (_e8428_ > 0u);
                                                if _e8429_ {
                                                    if (_e7107_ < _e8428_) {
                                                        let _e8431_ = (_e7107_ + _e8428_);
                                                        if (_e8431_ < 1024u) {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8434_ = scan_scratch[_e8431_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8435_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8435_ + _e8434_);
                                                        let _e8437_ = (256u + _e8431_);
                                                        if (_e8437_ < 1024u) {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8440_ = scan_scratch[_e8437_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8441_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8441_ + _e8440_);
                                                        let _e8443_ = (512u + _e8431_);
                                                        if (_e8443_ < 1024u) {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8446_ = scan_scratch[_e8443_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8447_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8447_ + _e8446_);
                                                        let _e8449_ = (768u + _e8431_);
                                                        if (_e8449_ < 1024u) {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8452_ = scan_scratch[_e8449_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_19987_ = true;
                                                            break;
                                                        }
                                                        let _e8453_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8453_ + _e8452_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16547_ = (_e8428_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16547_ = u32();
                                                }
                                                let _e8458_ = phi_16547_;
                                                phi_16546_ = _e8458_;
                                                phi_19987_ = _e8348_;
                                                if !(_e8429_) {
                                                    break;
                                                }
                                            }
                                            let _e8461_ = phi_19987_;
                                            if _e8461_ {
                                                break;
                                            }
                                            let _e8462_ = scan_scratch[0];
                                            let _e8463_ = bitcast<u32>(_e8462_);
                                            let _e8464_ = (_e8463_ & 2139095040u);
                                            if (_e8464_ == 2139095040u) {
                                                phi_16647_ = true;
                                            } else {
                                                phi_16647_ = (_e8464_ == 0u);
                                            }
                                            let _e8468_ = phi_16647_;
                                            let _e8471_ = scan_scratch[256];
                                            let _e8472_ = bitcast<u32>(_e8471_);
                                            let _e8473_ = (_e8472_ & 2139095040u);
                                            if (_e8473_ == 2139095040u) {
                                                phi_16665_ = true;
                                            } else {
                                                phi_16665_ = (_e8473_ == 0u);
                                            }
                                            let _e8477_ = phi_16665_;
                                            let _e8480_ = scan_scratch[512];
                                            let _e8481_ = bitcast<u32>(_e8480_);
                                            let _e8482_ = (_e8481_ & 2139095040u);
                                            if (_e8482_ == 2139095040u) {
                                                phi_16683_ = true;
                                            } else {
                                                phi_16683_ = (_e8482_ == 0u);
                                            }
                                            let _e8486_ = phi_16683_;
                                            let _e8489_ = scan_scratch[768];
                                            let _e8490_ = bitcast<u32>(_e8489_);
                                            let _e8491_ = (_e8490_ & 2139095040u);
                                            if (_e8491_ == 2139095040u) {
                                                phi_16701_ = true;
                                            } else {
                                                phi_16701_ = (_e8491_ == 0u);
                                            }
                                            let _e8495_ = phi_16701_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8499_ = (_e8390_ < _e101_);
                                                if _e8499_ {
                                                    if _e8499_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8390_] = vec4<f32>(bitcast<f32>(select(_e8463_, 0u, _e8468_)), bitcast<f32>(select(_e8472_, 0u, _e8477_)), bitcast<f32>(select(_e8481_, 0u, _e8486_)), bitcast<f32>(select(_e8490_, 0u, _e8495_)));
                                                }
                                            }
                                            let _e8502_ = (_e7094_ + 12u);
                                            let _e8503_ = bitcast<u32>(_e4145_);
                                            let _e8504_ = (_e8503_ & 2139095040u);
                                            if (_e8504_ == 2139095040u) {
                                                phi_16734_ = true;
                                            } else {
                                                phi_16734_ = (_e8504_ == 0u);
                                            }
                                            let _e8508_ = phi_16734_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8503_, 0u, _e8508_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = 0f;
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = 0f;
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = 0f;
                                            workgroupBarrier();
                                            phi_16816_ = 128u;
                                            loop {
                                                let _e8512_ = phi_16816_;
                                                let _e8513_ = (_e8512_ > 0u);
                                                if _e8513_ {
                                                    if (_e7107_ < _e8512_) {
                                                        let _e8515_ = (_e7107_ + _e8512_);
                                                        if (_e8515_ < 1024u) {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8518_ = scan_scratch[_e8515_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8519_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8519_ + _e8518_);
                                                        let _e8521_ = (256u + _e8515_);
                                                        if (_e8521_ < 1024u) {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8524_ = scan_scratch[_e8521_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8525_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8525_ + _e8524_);
                                                        let _e8527_ = (512u + _e8515_);
                                                        if (_e8527_ < 1024u) {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8530_ = scan_scratch[_e8527_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8531_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8531_ + _e8530_);
                                                        let _e8533_ = (768u + _e8515_);
                                                        if (_e8533_ < 1024u) {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8536_ = scan_scratch[_e8533_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20009_ = true;
                                                            break;
                                                        }
                                                        let _e8537_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8537_ + _e8536_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16817_ = (_e8512_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16817_ = u32();
                                                }
                                                let _e8542_ = phi_16817_;
                                                phi_16816_ = _e8542_;
                                                phi_20009_ = _e8461_;
                                                if !(_e8513_) {
                                                    break;
                                                }
                                            }
                                            let _e8545_ = phi_20009_;
                                            if _e8545_ {
                                                break;
                                            }
                                            let _e8546_ = scan_scratch[0];
                                            let _e8547_ = bitcast<u32>(_e8546_);
                                            let _e8548_ = (_e8547_ & 2139095040u);
                                            if (_e8548_ == 2139095040u) {
                                                phi_16917_ = true;
                                            } else {
                                                phi_16917_ = (_e8548_ == 0u);
                                            }
                                            let _e8552_ = phi_16917_;
                                            let _e8555_ = scan_scratch[256];
                                            let _e8556_ = bitcast<u32>(_e8555_);
                                            let _e8557_ = (_e8556_ & 2139095040u);
                                            if (_e8557_ == 2139095040u) {
                                                phi_16935_ = true;
                                            } else {
                                                phi_16935_ = (_e8557_ == 0u);
                                            }
                                            let _e8561_ = phi_16935_;
                                            let _e8564_ = scan_scratch[512];
                                            let _e8565_ = bitcast<u32>(_e8564_);
                                            let _e8566_ = (_e8565_ & 2139095040u);
                                            if (_e8566_ == 2139095040u) {
                                                phi_16953_ = true;
                                            } else {
                                                phi_16953_ = (_e8566_ == 0u);
                                            }
                                            let _e8570_ = phi_16953_;
                                            let _e8573_ = scan_scratch[768];
                                            let _e8574_ = bitcast<u32>(_e8573_);
                                            let _e8575_ = (_e8574_ & 2139095040u);
                                            if (_e8575_ == 2139095040u) {
                                                phi_16971_ = true;
                                            } else {
                                                phi_16971_ = (_e8575_ == 0u);
                                            }
                                            let _e8579_ = phi_16971_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8583_ = (_e8502_ < _e101_);
                                                if _e8583_ {
                                                    if _e8583_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8502_] = vec4<f32>(bitcast<f32>(select(_e8547_, 0u, _e8552_)), bitcast<f32>(select(_e8556_, 0u, _e8561_)), bitcast<f32>(select(_e8565_, 0u, _e8570_)), bitcast<f32>(select(_e8574_, 0u, _e8579_)));
                                                }
                                            }
                                            phi_20043_ = _e8545_;
                                        } else {
                                            phi_20043_ = _e7712_;
                                        }
                                        let _e8587_ = phi_20043_;
                                        if (_e282_ == 0u) {
                                            let _e8589_ = (_e7094_ + 13u);
                                            let _e8594_ = bitcast<u32>(_e7091_.x);
                                            let _e8595_ = (_e8594_ & 2139095040u);
                                            if (_e8595_ == 2139095040u) {
                                                phi_17012_ = true;
                                            } else {
                                                phi_17012_ = (_e8595_ == 0u);
                                            }
                                            let _e8599_ = phi_17012_;
                                            let _e8602_ = bitcast<u32>(_e7091_.y);
                                            let _e8603_ = (_e8602_ & 2139095040u);
                                            if (_e8603_ == 2139095040u) {
                                                phi_17028_ = true;
                                            } else {
                                                phi_17028_ = (_e8603_ == 0u);
                                            }
                                            let _e8607_ = phi_17028_;
                                            let _e8610_ = bitcast<u32>(_e7091_.z);
                                            let _e8611_ = (_e8610_ & 2139095040u);
                                            if (_e8611_ == 2139095040u) {
                                                phi_17044_ = true;
                                            } else {
                                                phi_17044_ = (_e8611_ == 0u);
                                            }
                                            let _e8615_ = phi_17044_;
                                            let _e8618_ = bitcast<u32>(_e7091_.w);
                                            let _e8619_ = (_e8618_ & 2139095040u);
                                            if (_e8619_ == 2139095040u) {
                                                phi_17060_ = true;
                                            } else {
                                                phi_17060_ = (_e8619_ == 0u);
                                            }
                                            let _e8623_ = phi_17060_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8594_, 0u, _e8599_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8602_, 0u, _e8607_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8610_, 0u, _e8615_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8618_, 0u, _e8623_));
                                            workgroupBarrier();
                                            phi_17094_ = 128u;
                                            loop {
                                                let _e8627_ = phi_17094_;
                                                let _e8628_ = (_e8627_ > 0u);
                                                if _e8628_ {
                                                    if (_e7107_ < _e8627_) {
                                                        let _e8630_ = (_e7107_ + _e8627_);
                                                        if (_e8630_ < 1024u) {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8633_ = scan_scratch[_e8630_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8634_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8634_ + _e8633_);
                                                        let _e8636_ = (256u + _e8630_);
                                                        if (_e8636_ < 1024u) {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8639_ = scan_scratch[_e8636_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8640_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8640_ + _e8639_);
                                                        let _e8642_ = (512u + _e8630_);
                                                        if (_e8642_ < 1024u) {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8645_ = scan_scratch[_e8642_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8646_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8646_ + _e8645_);
                                                        let _e8648_ = (768u + _e8630_);
                                                        if (_e8648_ < 1024u) {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8651_ = scan_scratch[_e8648_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20031_ = true;
                                                            break;
                                                        }
                                                        let _e8652_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8652_ + _e8651_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17095_ = (_e8627_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17095_ = u32();
                                                }
                                                let _e8657_ = phi_17095_;
                                                phi_17094_ = _e8657_;
                                                phi_20031_ = _e8587_;
                                                if !(_e8628_) {
                                                    break;
                                                }
                                            }
                                            let _e8660_ = phi_20031_;
                                            if _e8660_ {
                                                break;
                                            }
                                            let _e8661_ = scan_scratch[0];
                                            let _e8662_ = bitcast<u32>(_e8661_);
                                            let _e8663_ = (_e8662_ & 2139095040u);
                                            if (_e8663_ == 2139095040u) {
                                                phi_17195_ = true;
                                            } else {
                                                phi_17195_ = (_e8663_ == 0u);
                                            }
                                            let _e8667_ = phi_17195_;
                                            let _e8670_ = scan_scratch[256];
                                            let _e8671_ = bitcast<u32>(_e8670_);
                                            let _e8672_ = (_e8671_ & 2139095040u);
                                            if (_e8672_ == 2139095040u) {
                                                phi_17213_ = true;
                                            } else {
                                                phi_17213_ = (_e8672_ == 0u);
                                            }
                                            let _e8676_ = phi_17213_;
                                            let _e8679_ = scan_scratch[512];
                                            let _e8680_ = bitcast<u32>(_e8679_);
                                            let _e8681_ = (_e8680_ & 2139095040u);
                                            if (_e8681_ == 2139095040u) {
                                                phi_17231_ = true;
                                            } else {
                                                phi_17231_ = (_e8681_ == 0u);
                                            }
                                            let _e8685_ = phi_17231_;
                                            let _e8688_ = scan_scratch[768];
                                            let _e8689_ = bitcast<u32>(_e8688_);
                                            let _e8690_ = (_e8689_ & 2139095040u);
                                            if (_e8690_ == 2139095040u) {
                                                phi_17249_ = true;
                                            } else {
                                                phi_17249_ = (_e8690_ == 0u);
                                            }
                                            let _e8694_ = phi_17249_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8698_ = (_e8589_ < _e101_);
                                                if _e8698_ {
                                                    if _e8698_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8589_] = vec4<f32>(bitcast<f32>(select(_e8662_, 0u, _e8667_)), bitcast<f32>(select(_e8671_, 0u, _e8676_)), bitcast<f32>(select(_e8680_, 0u, _e8685_)), bitcast<f32>(select(_e8689_, 0u, _e8694_)));
                                                }
                                            }
                                            let _e8701_ = (_e7094_ + 14u);
                                            let _e8706_ = bitcast<u32>(_e7089_.x);
                                            let _e8707_ = (_e8706_ & 2139095040u);
                                            if (_e8707_ == 2139095040u) {
                                                phi_17286_ = true;
                                            } else {
                                                phi_17286_ = (_e8707_ == 0u);
                                            }
                                            let _e8711_ = phi_17286_;
                                            let _e8714_ = bitcast<u32>(_e7089_.y);
                                            let _e8715_ = (_e8714_ & 2139095040u);
                                            if (_e8715_ == 2139095040u) {
                                                phi_17302_ = true;
                                            } else {
                                                phi_17302_ = (_e8715_ == 0u);
                                            }
                                            let _e8719_ = phi_17302_;
                                            let _e8722_ = bitcast<u32>(_e7089_.z);
                                            let _e8723_ = (_e8722_ & 2139095040u);
                                            if (_e8723_ == 2139095040u) {
                                                phi_17318_ = true;
                                            } else {
                                                phi_17318_ = (_e8723_ == 0u);
                                            }
                                            let _e8727_ = phi_17318_;
                                            let _e8730_ = bitcast<u32>(_e7089_.w);
                                            let _e8731_ = (_e8730_ & 2139095040u);
                                            if (_e8731_ == 2139095040u) {
                                                phi_17334_ = true;
                                            } else {
                                                phi_17334_ = (_e8731_ == 0u);
                                            }
                                            let _e8735_ = phi_17334_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8706_, 0u, _e8711_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8714_, 0u, _e8719_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8722_, 0u, _e8727_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8730_, 0u, _e8735_));
                                            workgroupBarrier();
                                            phi_17368_ = 128u;
                                            loop {
                                                let _e8739_ = phi_17368_;
                                                let _e8740_ = (_e8739_ > 0u);
                                                if _e8740_ {
                                                    if (_e7107_ < _e8739_) {
                                                        let _e8742_ = (_e7107_ + _e8739_);
                                                        if (_e8742_ < 1024u) {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8745_ = scan_scratch[_e8742_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8746_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8746_ + _e8745_);
                                                        let _e8748_ = (256u + _e8742_);
                                                        if (_e8748_ < 1024u) {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8751_ = scan_scratch[_e8748_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8752_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8752_ + _e8751_);
                                                        let _e8754_ = (512u + _e8742_);
                                                        if (_e8754_ < 1024u) {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8757_ = scan_scratch[_e8754_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8758_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8758_ + _e8757_);
                                                        let _e8760_ = (768u + _e8742_);
                                                        if (_e8760_ < 1024u) {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8763_ = scan_scratch[_e8760_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20054_ = true;
                                                            break;
                                                        }
                                                        let _e8764_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8764_ + _e8763_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17369_ = (_e8739_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17369_ = u32();
                                                }
                                                let _e8769_ = phi_17369_;
                                                phi_17368_ = _e8769_;
                                                phi_20054_ = _e8660_;
                                                if !(_e8740_) {
                                                    break;
                                                }
                                            }
                                            let _e8772_ = phi_20054_;
                                            if _e8772_ {
                                                break;
                                            }
                                            let _e8773_ = scan_scratch[0];
                                            let _e8774_ = bitcast<u32>(_e8773_);
                                            let _e8775_ = (_e8774_ & 2139095040u);
                                            if (_e8775_ == 2139095040u) {
                                                phi_17469_ = true;
                                            } else {
                                                phi_17469_ = (_e8775_ == 0u);
                                            }
                                            let _e8779_ = phi_17469_;
                                            let _e8782_ = scan_scratch[256];
                                            let _e8783_ = bitcast<u32>(_e8782_);
                                            let _e8784_ = (_e8783_ & 2139095040u);
                                            if (_e8784_ == 2139095040u) {
                                                phi_17487_ = true;
                                            } else {
                                                phi_17487_ = (_e8784_ == 0u);
                                            }
                                            let _e8788_ = phi_17487_;
                                            let _e8791_ = scan_scratch[512];
                                            let _e8792_ = bitcast<u32>(_e8791_);
                                            let _e8793_ = (_e8792_ & 2139095040u);
                                            if (_e8793_ == 2139095040u) {
                                                phi_17505_ = true;
                                            } else {
                                                phi_17505_ = (_e8793_ == 0u);
                                            }
                                            let _e8797_ = phi_17505_;
                                            let _e8800_ = scan_scratch[768];
                                            let _e8801_ = bitcast<u32>(_e8800_);
                                            let _e8802_ = (_e8801_ & 2139095040u);
                                            if (_e8802_ == 2139095040u) {
                                                phi_17523_ = true;
                                            } else {
                                                phi_17523_ = (_e8802_ == 0u);
                                            }
                                            let _e8806_ = phi_17523_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8810_ = (_e8701_ < _e101_);
                                                if _e8810_ {
                                                    if _e8810_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8701_] = vec4<f32>(bitcast<f32>(select(_e8774_, 0u, _e8779_)), bitcast<f32>(select(_e8783_, 0u, _e8788_)), bitcast<f32>(select(_e8792_, 0u, _e8797_)), bitcast<f32>(select(_e8801_, 0u, _e8806_)));
                                                }
                                            }
                                            let _e8813_ = (_e7094_ + 15u);
                                            let _e8818_ = bitcast<u32>(_e7087_.x);
                                            let _e8819_ = (_e8818_ & 2139095040u);
                                            if (_e8819_ == 2139095040u) {
                                                phi_17560_ = true;
                                            } else {
                                                phi_17560_ = (_e8819_ == 0u);
                                            }
                                            let _e8823_ = phi_17560_;
                                            let _e8826_ = bitcast<u32>(_e7087_.y);
                                            let _e8827_ = (_e8826_ & 2139095040u);
                                            if (_e8827_ == 2139095040u) {
                                                phi_17576_ = true;
                                            } else {
                                                phi_17576_ = (_e8827_ == 0u);
                                            }
                                            let _e8831_ = phi_17576_;
                                            let _e8834_ = bitcast<u32>(_e7087_.z);
                                            let _e8835_ = (_e8834_ & 2139095040u);
                                            if (_e8835_ == 2139095040u) {
                                                phi_17592_ = true;
                                            } else {
                                                phi_17592_ = (_e8835_ == 0u);
                                            }
                                            let _e8839_ = phi_17592_;
                                            let _e8842_ = bitcast<u32>(_e7087_.w);
                                            let _e8843_ = (_e8842_ & 2139095040u);
                                            if (_e8843_ == 2139095040u) {
                                                phi_17608_ = true;
                                            } else {
                                                phi_17608_ = (_e8843_ == 0u);
                                            }
                                            let _e8847_ = phi_17608_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8818_, 0u, _e8823_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8826_, 0u, _e8831_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8834_, 0u, _e8839_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8842_, 0u, _e8847_));
                                            workgroupBarrier();
                                            phi_17642_ = 128u;
                                            loop {
                                                let _e8851_ = phi_17642_;
                                                let _e8852_ = (_e8851_ > 0u);
                                                if _e8852_ {
                                                    if (_e7107_ < _e8851_) {
                                                        let _e8854_ = (_e7107_ + _e8851_);
                                                        if (_e8854_ < 1024u) {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8857_ = scan_scratch[_e8854_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8858_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8858_ + _e8857_);
                                                        let _e8860_ = (256u + _e8854_);
                                                        if (_e8860_ < 1024u) {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8863_ = scan_scratch[_e8860_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8864_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8864_ + _e8863_);
                                                        let _e8866_ = (512u + _e8854_);
                                                        if (_e8866_ < 1024u) {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8869_ = scan_scratch[_e8866_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8870_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8870_ + _e8869_);
                                                        let _e8872_ = (768u + _e8854_);
                                                        if (_e8872_ < 1024u) {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8875_ = scan_scratch[_e8872_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20076_ = true;
                                                            break;
                                                        }
                                                        let _e8876_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8876_ + _e8875_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17643_ = (_e8851_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17643_ = u32();
                                                }
                                                let _e8881_ = phi_17643_;
                                                phi_17642_ = _e8881_;
                                                phi_20076_ = _e8772_;
                                                if !(_e8852_) {
                                                    break;
                                                }
                                            }
                                            let _e8884_ = phi_20076_;
                                            if _e8884_ {
                                                break;
                                            }
                                            let _e8885_ = scan_scratch[0];
                                            let _e8886_ = bitcast<u32>(_e8885_);
                                            let _e8887_ = (_e8886_ & 2139095040u);
                                            if (_e8887_ == 2139095040u) {
                                                phi_17743_ = true;
                                            } else {
                                                phi_17743_ = (_e8887_ == 0u);
                                            }
                                            let _e8891_ = phi_17743_;
                                            let _e8894_ = scan_scratch[256];
                                            let _e8895_ = bitcast<u32>(_e8894_);
                                            let _e8896_ = (_e8895_ & 2139095040u);
                                            if (_e8896_ == 2139095040u) {
                                                phi_17761_ = true;
                                            } else {
                                                phi_17761_ = (_e8896_ == 0u);
                                            }
                                            let _e8900_ = phi_17761_;
                                            let _e8903_ = scan_scratch[512];
                                            let _e8904_ = bitcast<u32>(_e8903_);
                                            let _e8905_ = (_e8904_ & 2139095040u);
                                            if (_e8905_ == 2139095040u) {
                                                phi_17779_ = true;
                                            } else {
                                                phi_17779_ = (_e8905_ == 0u);
                                            }
                                            let _e8909_ = phi_17779_;
                                            let _e8912_ = scan_scratch[768];
                                            let _e8913_ = bitcast<u32>(_e8912_);
                                            let _e8914_ = (_e8913_ & 2139095040u);
                                            if (_e8914_ == 2139095040u) {
                                                phi_17797_ = true;
                                            } else {
                                                phi_17797_ = (_e8914_ == 0u);
                                            }
                                            let _e8918_ = phi_17797_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e8922_ = (_e8813_ < _e101_);
                                                if _e8922_ {
                                                    if _e8922_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8813_] = vec4<f32>(bitcast<f32>(select(_e8886_, 0u, _e8891_)), bitcast<f32>(select(_e8895_, 0u, _e8900_)), bitcast<f32>(select(_e8904_, 0u, _e8909_)), bitcast<f32>(select(_e8913_, 0u, _e8918_)));
                                                }
                                            }
                                            let _e8925_ = (_e7094_ + 16u);
                                            let _e8930_ = bitcast<u32>(_e7085_.x);
                                            let _e8931_ = (_e8930_ & 2139095040u);
                                            if (_e8931_ == 2139095040u) {
                                                phi_17834_ = true;
                                            } else {
                                                phi_17834_ = (_e8931_ == 0u);
                                            }
                                            let _e8935_ = phi_17834_;
                                            let _e8938_ = bitcast<u32>(_e7085_.y);
                                            let _e8939_ = (_e8938_ & 2139095040u);
                                            if (_e8939_ == 2139095040u) {
                                                phi_17850_ = true;
                                            } else {
                                                phi_17850_ = (_e8939_ == 0u);
                                            }
                                            let _e8943_ = phi_17850_;
                                            let _e8946_ = bitcast<u32>(_e7085_.z);
                                            let _e8947_ = (_e8946_ & 2139095040u);
                                            if (_e8947_ == 2139095040u) {
                                                phi_17866_ = true;
                                            } else {
                                                phi_17866_ = (_e8947_ == 0u);
                                            }
                                            let _e8951_ = phi_17866_;
                                            let _e8954_ = bitcast<u32>(_e7085_.w);
                                            let _e8955_ = (_e8954_ & 2139095040u);
                                            if (_e8955_ == 2139095040u) {
                                                phi_17882_ = true;
                                            } else {
                                                phi_17882_ = (_e8955_ == 0u);
                                            }
                                            let _e8959_ = phi_17882_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e8930_, 0u, _e8935_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e8938_, 0u, _e8943_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e8946_, 0u, _e8951_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e8954_, 0u, _e8959_));
                                            workgroupBarrier();
                                            phi_17916_ = 128u;
                                            loop {
                                                let _e8963_ = phi_17916_;
                                                let _e8964_ = (_e8963_ > 0u);
                                                if _e8964_ {
                                                    if (_e7107_ < _e8963_) {
                                                        let _e8966_ = (_e7107_ + _e8963_);
                                                        if (_e8966_ < 1024u) {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8969_ = scan_scratch[_e8966_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8970_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e8970_ + _e8969_);
                                                        let _e8972_ = (256u + _e8966_);
                                                        if (_e8972_ < 1024u) {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8975_ = scan_scratch[_e8972_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8976_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e8976_ + _e8975_);
                                                        let _e8978_ = (512u + _e8966_);
                                                        if (_e8978_ < 1024u) {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8981_ = scan_scratch[_e8978_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8982_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e8982_ + _e8981_);
                                                        let _e8984_ = (768u + _e8966_);
                                                        if (_e8984_ < 1024u) {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8987_ = scan_scratch[_e8984_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20098_ = true;
                                                            break;
                                                        }
                                                        let _e8988_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e8988_ + _e8987_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17917_ = (_e8963_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17917_ = u32();
                                                }
                                                let _e8993_ = phi_17917_;
                                                phi_17916_ = _e8993_;
                                                phi_20098_ = _e8884_;
                                                if !(_e8964_) {
                                                    break;
                                                }
                                            }
                                            let _e8996_ = phi_20098_;
                                            if _e8996_ {
                                                break;
                                            }
                                            let _e8997_ = scan_scratch[0];
                                            let _e8998_ = bitcast<u32>(_e8997_);
                                            let _e8999_ = (_e8998_ & 2139095040u);
                                            if (_e8999_ == 2139095040u) {
                                                phi_18017_ = true;
                                            } else {
                                                phi_18017_ = (_e8999_ == 0u);
                                            }
                                            let _e9003_ = phi_18017_;
                                            let _e9006_ = scan_scratch[256];
                                            let _e9007_ = bitcast<u32>(_e9006_);
                                            let _e9008_ = (_e9007_ & 2139095040u);
                                            if (_e9008_ == 2139095040u) {
                                                phi_18035_ = true;
                                            } else {
                                                phi_18035_ = (_e9008_ == 0u);
                                            }
                                            let _e9012_ = phi_18035_;
                                            let _e9015_ = scan_scratch[512];
                                            let _e9016_ = bitcast<u32>(_e9015_);
                                            let _e9017_ = (_e9016_ & 2139095040u);
                                            if (_e9017_ == 2139095040u) {
                                                phi_18053_ = true;
                                            } else {
                                                phi_18053_ = (_e9017_ == 0u);
                                            }
                                            let _e9021_ = phi_18053_;
                                            let _e9024_ = scan_scratch[768];
                                            let _e9025_ = bitcast<u32>(_e9024_);
                                            let _e9026_ = (_e9025_ & 2139095040u);
                                            if (_e9026_ == 2139095040u) {
                                                phi_18071_ = true;
                                            } else {
                                                phi_18071_ = (_e9026_ == 0u);
                                            }
                                            let _e9030_ = phi_18071_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e9034_ = (_e8925_ < _e101_);
                                                if _e9034_ {
                                                    if _e9034_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8925_] = vec4<f32>(bitcast<f32>(select(_e8998_, 0u, _e9003_)), bitcast<f32>(select(_e9007_, 0u, _e9012_)), bitcast<f32>(select(_e9016_, 0u, _e9021_)), bitcast<f32>(select(_e9025_, 0u, _e9030_)));
                                                }
                                            }
                                            let _e9037_ = (_e7094_ + 17u);
                                            let _e9042_ = bitcast<u32>(_e7083_.x);
                                            let _e9043_ = (_e9042_ & 2139095040u);
                                            if (_e9043_ == 2139095040u) {
                                                phi_18108_ = true;
                                            } else {
                                                phi_18108_ = (_e9043_ == 0u);
                                            }
                                            let _e9047_ = phi_18108_;
                                            let _e9050_ = bitcast<u32>(_e7083_.y);
                                            let _e9051_ = (_e9050_ & 2139095040u);
                                            if (_e9051_ == 2139095040u) {
                                                phi_18124_ = true;
                                            } else {
                                                phi_18124_ = (_e9051_ == 0u);
                                            }
                                            let _e9055_ = phi_18124_;
                                            let _e9058_ = bitcast<u32>(_e7083_.z);
                                            let _e9059_ = (_e9058_ & 2139095040u);
                                            if (_e9059_ == 2139095040u) {
                                                phi_18140_ = true;
                                            } else {
                                                phi_18140_ = (_e9059_ == 0u);
                                            }
                                            let _e9063_ = phi_18140_;
                                            let _e9066_ = bitcast<u32>(_e7083_.w);
                                            let _e9067_ = (_e9066_ & 2139095040u);
                                            if (_e9067_ == 2139095040u) {
                                                phi_18156_ = true;
                                            } else {
                                                phi_18156_ = (_e9067_ == 0u);
                                            }
                                            let _e9071_ = phi_18156_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e9042_, 0u, _e9047_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e9050_, 0u, _e9055_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e9058_, 0u, _e9063_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e9066_, 0u, _e9071_));
                                            workgroupBarrier();
                                            phi_18190_ = 128u;
                                            loop {
                                                let _e9075_ = phi_18190_;
                                                let _e9076_ = (_e9075_ > 0u);
                                                if _e9076_ {
                                                    if (_e7107_ < _e9075_) {
                                                        let _e9078_ = (_e7107_ + _e9075_);
                                                        if (_e9078_ < 1024u) {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9081_ = scan_scratch[_e9078_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9082_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e9082_ + _e9081_);
                                                        let _e9084_ = (256u + _e9078_);
                                                        if (_e9084_ < 1024u) {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9087_ = scan_scratch[_e9084_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9088_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e9088_ + _e9087_);
                                                        let _e9090_ = (512u + _e9078_);
                                                        if (_e9090_ < 1024u) {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9093_ = scan_scratch[_e9090_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9094_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e9094_ + _e9093_);
                                                        let _e9096_ = (768u + _e9078_);
                                                        if (_e9096_ < 1024u) {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9099_ = scan_scratch[_e9096_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20120_ = true;
                                                            break;
                                                        }
                                                        let _e9100_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e9100_ + _e9099_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18191_ = (_e9075_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18191_ = u32();
                                                }
                                                let _e9105_ = phi_18191_;
                                                phi_18190_ = _e9105_;
                                                phi_20120_ = _e8996_;
                                                if !(_e9076_) {
                                                    break;
                                                }
                                            }
                                            let _e9108_ = phi_20120_;
                                            if _e9108_ {
                                                break;
                                            }
                                            let _e9109_ = scan_scratch[0];
                                            let _e9110_ = bitcast<u32>(_e9109_);
                                            let _e9111_ = (_e9110_ & 2139095040u);
                                            if (_e9111_ == 2139095040u) {
                                                phi_18291_ = true;
                                            } else {
                                                phi_18291_ = (_e9111_ == 0u);
                                            }
                                            let _e9115_ = phi_18291_;
                                            let _e9118_ = scan_scratch[256];
                                            let _e9119_ = bitcast<u32>(_e9118_);
                                            let _e9120_ = (_e9119_ & 2139095040u);
                                            if (_e9120_ == 2139095040u) {
                                                phi_18309_ = true;
                                            } else {
                                                phi_18309_ = (_e9120_ == 0u);
                                            }
                                            let _e9124_ = phi_18309_;
                                            let _e9127_ = scan_scratch[512];
                                            let _e9128_ = bitcast<u32>(_e9127_);
                                            let _e9129_ = (_e9128_ & 2139095040u);
                                            if (_e9129_ == 2139095040u) {
                                                phi_18327_ = true;
                                            } else {
                                                phi_18327_ = (_e9129_ == 0u);
                                            }
                                            let _e9133_ = phi_18327_;
                                            let _e9136_ = scan_scratch[768];
                                            let _e9137_ = bitcast<u32>(_e9136_);
                                            let _e9138_ = (_e9137_ & 2139095040u);
                                            if (_e9138_ == 2139095040u) {
                                                phi_18345_ = true;
                                            } else {
                                                phi_18345_ = (_e9138_ == 0u);
                                            }
                                            let _e9142_ = phi_18345_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e9146_ = (_e9037_ < _e101_);
                                                if _e9146_ {
                                                    if _e9146_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9037_] = vec4<f32>(bitcast<f32>(select(_e9110_, 0u, _e9115_)), bitcast<f32>(select(_e9119_, 0u, _e9124_)), bitcast<f32>(select(_e9128_, 0u, _e9133_)), bitcast<f32>(select(_e9137_, 0u, _e9142_)));
                                                }
                                            }
                                            let _e9149_ = (_e7094_ + 18u);
                                            let _e9154_ = bitcast<u32>(_e7081_.x);
                                            let _e9155_ = (_e9154_ & 2139095040u);
                                            if (_e9155_ == 2139095040u) {
                                                phi_18382_ = true;
                                            } else {
                                                phi_18382_ = (_e9155_ == 0u);
                                            }
                                            let _e9159_ = phi_18382_;
                                            let _e9162_ = bitcast<u32>(_e7081_.y);
                                            let _e9163_ = (_e9162_ & 2139095040u);
                                            if (_e9163_ == 2139095040u) {
                                                phi_18398_ = true;
                                            } else {
                                                phi_18398_ = (_e9163_ == 0u);
                                            }
                                            let _e9167_ = phi_18398_;
                                            let _e9170_ = bitcast<u32>(_e7081_.z);
                                            let _e9171_ = (_e9170_ & 2139095040u);
                                            if (_e9171_ == 2139095040u) {
                                                phi_18414_ = true;
                                            } else {
                                                phi_18414_ = (_e9171_ == 0u);
                                            }
                                            let _e9175_ = phi_18414_;
                                            let _e9178_ = bitcast<u32>(_e7081_.w);
                                            let _e9179_ = (_e9178_ & 2139095040u);
                                            if (_e9179_ == 2139095040u) {
                                                phi_18430_ = true;
                                            } else {
                                                phi_18430_ = (_e9179_ == 0u);
                                            }
                                            let _e9183_ = phi_18430_;
                                            if _e7140_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7107_] = bitcast<f32>(select(_e9154_, 0u, _e9159_));
                                            if _e7143_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7142_] = bitcast<f32>(select(_e9162_, 0u, _e9167_));
                                            if _e7146_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7145_] = bitcast<f32>(select(_e9170_, 0u, _e9175_));
                                            if _e7149_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7148_] = bitcast<f32>(select(_e9178_, 0u, _e9183_));
                                            workgroupBarrier();
                                            phi_18464_ = 128u;
                                            loop {
                                                let _e9187_ = phi_18464_;
                                                let _e9188_ = (_e9187_ > 0u);
                                                if _e9188_ {
                                                    if (_e7107_ < _e9187_) {
                                                        let _e9190_ = (_e7107_ + _e9187_);
                                                        if (_e9190_ < 1024u) {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9193_ = scan_scratch[_e9190_];
                                                        if _e7140_ {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9194_ = scan_scratch[_e7107_];
                                                        scan_scratch[_e7107_] = (_e9194_ + _e9193_);
                                                        let _e9196_ = (256u + _e9190_);
                                                        if (_e9196_ < 1024u) {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9199_ = scan_scratch[_e9196_];
                                                        if _e7143_ {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9200_ = scan_scratch[_e7142_];
                                                        scan_scratch[_e7142_] = (_e9200_ + _e9199_);
                                                        let _e9202_ = (512u + _e9190_);
                                                        if (_e9202_ < 1024u) {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9205_ = scan_scratch[_e9202_];
                                                        if _e7146_ {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9206_ = scan_scratch[_e7145_];
                                                        scan_scratch[_e7145_] = (_e9206_ + _e9205_);
                                                        let _e9208_ = (768u + _e9190_);
                                                        if (_e9208_ < 1024u) {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9211_ = scan_scratch[_e9208_];
                                                        if _e7149_ {
                                                        } else {
                                                            phi_20142_ = true;
                                                            break;
                                                        }
                                                        let _e9212_ = scan_scratch[_e7148_];
                                                        scan_scratch[_e7148_] = (_e9212_ + _e9211_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18465_ = (_e9187_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18465_ = u32();
                                                }
                                                let _e9217_ = phi_18465_;
                                                phi_18464_ = _e9217_;
                                                phi_20142_ = _e9108_;
                                                if !(_e9188_) {
                                                    break;
                                                }
                                            }
                                            let _e9220_ = phi_20142_;
                                            if _e9220_ {
                                                break;
                                            }
                                            let _e9221_ = scan_scratch[0];
                                            let _e9222_ = bitcast<u32>(_e9221_);
                                            let _e9223_ = (_e9222_ & 2139095040u);
                                            if (_e9223_ == 2139095040u) {
                                                phi_18565_ = true;
                                            } else {
                                                phi_18565_ = (_e9223_ == 0u);
                                            }
                                            let _e9227_ = phi_18565_;
                                            let _e9230_ = scan_scratch[256];
                                            let _e9231_ = bitcast<u32>(_e9230_);
                                            let _e9232_ = (_e9231_ & 2139095040u);
                                            if (_e9232_ == 2139095040u) {
                                                phi_18583_ = true;
                                            } else {
                                                phi_18583_ = (_e9232_ == 0u);
                                            }
                                            let _e9236_ = phi_18583_;
                                            let _e9239_ = scan_scratch[512];
                                            let _e9240_ = bitcast<u32>(_e9239_);
                                            let _e9241_ = (_e9240_ & 2139095040u);
                                            if (_e9241_ == 2139095040u) {
                                                phi_18601_ = true;
                                            } else {
                                                phi_18601_ = (_e9241_ == 0u);
                                            }
                                            let _e9245_ = phi_18601_;
                                            let _e9248_ = scan_scratch[768];
                                            let _e9249_ = bitcast<u32>(_e9248_);
                                            let _e9250_ = (_e9249_ & 2139095040u);
                                            if (_e9250_ == 2139095040u) {
                                                phi_18619_ = true;
                                            } else {
                                                phi_18619_ = (_e9250_ == 0u);
                                            }
                                            let _e9254_ = phi_18619_;
                                            workgroupBarrier();
                                            if _e7226_ {
                                                let _e9258_ = (_e9149_ < _e101_);
                                                if _e9258_ {
                                                    if _e9258_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9149_] = vec4<f32>(bitcast<f32>(select(_e9222_, 0u, _e9227_)), bitcast<f32>(select(_e9231_, 0u, _e9236_)), bitcast<f32>(select(_e9240_, 0u, _e9245_)), bitcast<f32>(select(_e9249_, 0u, _e9254_)));
                                                }
                                            }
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
fn strip_lm_adj_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
