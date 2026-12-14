struct type_7_ {
    member: array<vec4<f32>>,
}

struct type_14_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_15_ {
    member: type_14_,
}

struct type_20_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_21_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

struct type_23_ {
    member: array<vec4<f32>, 4>,
    member_1_: vec4<f32>,
    member_2_: vec4<f32>,
    member_3_: f32,
}

struct type_24_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
    member_6_: f32,
    member_7_: f32,
}

struct type_25_ {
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
var<private> sg_lid_1_: u32;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_15_;
@group(0) @binding(1) 
var<storage> inputs: type_7_;
@group(0) @binding(4) 
var<storage> tile_checkpoints: type_7_;
@group(0) @binding(5) 
var<storage> upstream_adjs: type_7_;
@group(0) @binding(6) 
var<storage, read_write> downstream_adjs: type_7_;
@group(0) @binding(7) 
var<storage, read_write> param_grads: type_7_;
@group(0) @binding(8) 
var<storage, read_write> tile_adj_boundaries: type_7_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_7_;
@group(0) @binding(3) 
var<storage> stage_params: type_7_;
var<workgroup> scan_scratch: array<f32, 1024>;

fn function_() {
    var phi_1287_: vec4<f32>;
    var phi_1300_: vec4<f32>;
    var phi_1313_: vec4<f32>;
    var phi_1326_: vec4<f32>;
    var phi_1339_: vec4<f32>;
    var phi_1352_: vec4<f32>;
    var phi_1365_: vec4<f32>;
    var phi_1378_: vec4<f32>;
    var phi_1391_: vec4<f32>;
    var phi_1404_: vec4<f32>;
    var phi_1417_: vec4<f32>;
    var phi_1430_: vec4<f32>;
    var phi_1443_: vec4<f32>;
    var phi_1457_: vec4<f32>;
    var phi_1470_: vec4<f32>;
    var phi_1483_: vec4<f32>;
    var phi_1496_: vec4<f32>;
    var phi_1509_: vec4<f32>;
    var phi_1522_: vec4<f32>;
    var phi_1572_: u32;
    var phi_2099_: vec4<f32>;
    var phi_2111_: bool;
    var phi_2128_: bool;
    var phi_2145_: bool;
    var phi_2162_: bool;
    var phi_2184_: vec4<f32>;
    var phi_2196_: bool;
    var phi_2213_: bool;
    var phi_2230_: bool;
    var phi_2247_: bool;
    var phi_2254_: vec4<f32>;
    var phi_1597_: vec4<f32>;
    var phi_1613_: vec4<f32>;
    var phi_1614_: vec4<f32>;
    var phi_1778_: bool;
    var phi_1795_: bool;
    var phi_1812_: bool;
    var phi_1829_: bool;
    var phi_1846_: bool;
    var phi_1863_: bool;
    var phi_1959_: bool;
    var phi_1975_: bool;
    var phi_1991_: bool;
    var phi_2007_: bool;
    var phi_2028_: bool;
    var phi_2044_: bool;
    var phi_2060_: bool;
    var phi_2076_: bool;
    var phi_1629_: bool;
    var phi_1646_: bool;
    var phi_1663_: bool;
    var phi_1711_: bool;
    var phi_1727_: bool;
    var phi_1743_: bool;
    var phi_1759_: bool;
    var phi_2084_: type_21_;
    var phi_2255_: vec4<f32>;
    var phi_2256_: vec4<f32>;
    var phi_2257_: vec4<f32>;
    var phi_2258_: vec4<f32>;
    var phi_2259_: vec4<f32>;
    var phi_2260_: vec4<f32>;
    var phi_2261_: vec4<f32>;
    var phi_2262_: vec4<f32>;
    var phi_2309_: vec4<f32>;
    var phi_2322_: vec4<f32>;
    var phi_2335_: vec4<f32>;
    var phi_2348_: vec4<f32>;
    var phi_2284_: vec4<f32>;
    var phi_2297_: vec4<f32>;
    var phi_2349_: vec4<f32>;
    var phi_2350_: vec4<f32>;
    var phi_2351_: vec4<f32>;
    var phi_2352_: vec4<f32>;
    var phi_2353_: vec4<f32>;
    var phi_2354_: vec4<f32>;
    var phi_2355_: vec4<f32>;
    var phi_2356_: vec4<f32>;
    var phi_2358_: vec4<f32>;
    var phi_2359_: vec4<f32>;
    var phi_2360_: vec4<f32>;
    var phi_2361_: vec4<f32>;
    var phi_2362_: bool;
    var phi_2385_: vec4<f32>;
    var phi_2398_: vec4<f32>;
    var phi_2411_: vec4<f32>;
    var phi_2424_: vec4<f32>;
    var phi_19053_: bool;
    var phi_2426_: vec4<f32>;
    var phi_2429_: vec4<f32>;
    var phi_2431_: vec4<f32>;
    var phi_2433_: vec4<f32>;
    var phi_2435_: vec4<f32>;
    var phi_2437_: vec4<f32>;
    var phi_2439_: vec4<f32>;
    var phi_2441_: vec4<f32>;
    var phi_2443_: u32;
    var phi_2461_: f32;
    var phi_2578_: bool;
    var phi_2584_: f32;
    var phi_2585_: f32;
    var phi_2526_: f32;
    var phi_2527_: f32;
    var phi_2586_: f32;
    var phi_2597_: f32;
    var phi_2714_: bool;
    var phi_2720_: f32;
    var phi_2721_: f32;
    var phi_2662_: f32;
    var phi_2663_: f32;
    var phi_2722_: f32;
    var phi_2733_: f32;
    var phi_2851_: bool;
    var phi_2857_: f32;
    var phi_2858_: f32;
    var phi_2799_: f32;
    var phi_2800_: f32;
    var phi_2859_: f32;
    var phi_2870_: f32;
    var phi_2988_: bool;
    var phi_2994_: f32;
    var phi_2995_: f32;
    var phi_2936_: f32;
    var phi_2937_: f32;
    var phi_2996_: f32;
    var phi_3007_: f32;
    var phi_3124_: bool;
    var phi_3130_: f32;
    var phi_3131_: f32;
    var phi_3072_: f32;
    var phi_3073_: f32;
    var phi_3132_: f32;
    var phi_3146_: f32;
    var phi_3147_: f32;
    var phi_3164_: f32;
    var phi_3165_: f32;
    var phi_3166_: f32;
    var phi_3184_: bool;
    var phi_3186_: bool;
    var phi_3187_: bool;
    var phi_3205_: f32;
    var phi_3216_: f32;
    var phi_3334_: bool;
    var phi_3340_: f32;
    var phi_3341_: f32;
    var phi_3282_: f32;
    var phi_3283_: f32;
    var phi_3342_: f32;
    var phi_3460_: bool;
    var phi_3466_: f32;
    var phi_3467_: f32;
    var phi_3408_: f32;
    var phi_3409_: f32;
    var phi_3468_: f32;
    var phi_3627_: bool;
    var phi_3633_: f32;
    var phi_3634_: f32;
    var phi_3575_: f32;
    var phi_3576_: f32;
    var phi_3635_: f32;
    var phi_3763_: bool;
    var phi_3769_: f32;
    var phi_3770_: f32;
    var phi_3711_: f32;
    var phi_3712_: f32;
    var phi_3771_: f32;
    var phi_3801_: type_20_;
    var phi_3812_: f32;
    var phi_3823_: f32;
    var phi_3969_: type_20_;
    var phi_3970_: type_20_;
    var phi_4076_: type_20_;
    var phi_4078_: u32;
    var phi_4081_: type_20_;
    var phi_4181_: type_20_;
    var phi_4183_: type_20_;
    var phi_4184_: bool;
    var phi_4188_: type_20_;
    var phi_4241_: type_20_;
    var phi_4079_: u32;
    var phi_4082_: type_20_;
    var phi_18985_: bool;
    var phi_4305_: array<f32, 2>;
    var phi_4328_: array<f32, 2>;
    var phi_4338_: u32;
    var phi_4339_: u32;
    var phi_4382_: bool;
    var phi_4399_: bool;
    var phi_4421_: vec4<f32>;
    var phi_4433_: vec4<f32>;
    var phi_4453_: bool;
    var phi_4469_: vec4<f32>;
    var phi_4486_: bool;
    var phi_4502_: vec4<f32>;
    var phi_4503_: vec4<f32>;
    var phi_4504_: vec4<f32>;
    var phi_4518_: f32;
    var phi_4529_: f32;
    var phi_4647_: bool;
    var phi_4653_: f32;
    var phi_4654_: f32;
    var phi_4595_: f32;
    var phi_4596_: f32;
    var phi_4655_: f32;
    var phi_4773_: bool;
    var phi_4779_: f32;
    var phi_4780_: f32;
    var phi_4721_: f32;
    var phi_4722_: f32;
    var phi_4781_: f32;
    var phi_4940_: bool;
    var phi_4946_: f32;
    var phi_4947_: f32;
    var phi_4888_: f32;
    var phi_4889_: f32;
    var phi_4948_: f32;
    var phi_5076_: bool;
    var phi_5082_: f32;
    var phi_5083_: f32;
    var phi_5024_: f32;
    var phi_5025_: f32;
    var phi_5084_: f32;
    var phi_5114_: type_20_;
    var phi_5125_: f32;
    var phi_5136_: f32;
    var phi_5282_: type_20_;
    var phi_5283_: type_20_;
    var phi_5389_: type_20_;
    var phi_5391_: u32;
    var phi_5394_: type_20_;
    var phi_5494_: type_20_;
    var phi_5496_: type_20_;
    var phi_5497_: bool;
    var phi_5501_: type_20_;
    var phi_5554_: type_20_;
    var phi_5392_: u32;
    var phi_5395_: type_20_;
    var phi_19278_: bool;
    var phi_5618_: array<f32, 2>;
    var phi_5641_: array<f32, 2>;
    var phi_5651_: u32;
    var phi_5652_: u32;
    var phi_5695_: bool;
    var phi_5712_: bool;
    var phi_5734_: vec4<f32>;
    var phi_5746_: vec4<f32>;
    var phi_5766_: bool;
    var phi_5782_: vec4<f32>;
    var phi_5799_: bool;
    var phi_5815_: vec4<f32>;
    var phi_5816_: vec4<f32>;
    var phi_5817_: vec4<f32>;
    var phi_19401_: bool;
    var phi_5818_: vec4<f32>;
    var phi_5819_: vec4<f32>;
    var phi_5820_: vec4<f32>;
    var phi_5821_: vec4<f32>;
    var phi_19400_: bool;
    var phi_5822_: vec4<f32>;
    var phi_5823_: vec4<f32>;
    var phi_5824_: vec4<f32>;
    var phi_5825_: vec4<f32>;
    var phi_5826_: vec4<f32>;
    var phi_5827_: vec4<f32>;
    var phi_5828_: vec4<f32>;
    var phi_5829_: vec4<f32>;
    var phi_19399_: bool;
    var phi_5830_: vec4<f32>;
    var phi_5831_: vec4<f32>;
    var phi_5832_: vec4<f32>;
    var phi_5833_: vec4<f32>;
    var phi_5834_: vec4<f32>;
    var phi_5835_: vec4<f32>;
    var phi_5836_: vec4<f32>;
    var phi_5837_: vec4<f32>;
    var phi_5838_: bool;
    var phi_6186_: f32;
    var phi_6197_: f32;
    var phi_6209_: f32;
    var phi_6220_: f32;
    var phi_6233_: f32;
    var phi_6238_: f32;
    var phi_6243_: f32;
    var phi_6248_: f32;
    var phi_6273_: f32;
    var phi_6274_: f32;
    var phi_6275_: f32;
    var phi_6276_: f32;
    var phi_6277_: f32;
    var phi_6278_: f32;
    var phi_6279_: f32;
    var phi_6280_: f32;
    var phi_6309_: f32;
    var phi_6312_: f32;
    var phi_6314_: f32;
    var phi_6316_: f32;
    var phi_6318_: u32;
    var phi_6320_: f32;
    var phi_6322_: f32;
    var phi_6324_: f32;
    var phi_6326_: f32;
    var phi_6387_: f32;
    var phi_6388_: f32;
    var phi_6389_: f32;
    var phi_6390_: f32;
    var phi_6310_: f32;
    var phi_6313_: f32;
    var phi_6315_: f32;
    var phi_6317_: f32;
    var phi_6319_: u32;
    var phi_6321_: f32;
    var phi_6323_: f32;
    var phi_6325_: f32;
    var phi_6327_: f32;
    var phi_19385_: bool;
    var phi_6470_: array<f32, 2>;
    var phi_6471_: array<f32, 2>;
    var phi_6481_: u32;
    var phi_6564_: vec4<f32>;
    var phi_6576_: vec4<f32>;
    var phi_6588_: vec4<f32>;
    var phi_6600_: vec4<f32>;
    var phi_6620_: bool;
    var phi_6636_: vec4<f32>;
    var phi_6653_: bool;
    var phi_6669_: vec4<f32>;
    var phi_6686_: bool;
    var phi_6702_: vec4<f32>;
    var phi_6719_: bool;
    var phi_6735_: vec4<f32>;
    var phi_6736_: vec4<f32>;
    var phi_6737_: vec4<f32>;
    var phi_6738_: vec4<f32>;
    var phi_6739_: vec4<f32>;
    var phi_5871_: f32;
    var phi_5882_: f32;
    var phi_5895_: f32;
    var phi_5900_: f32;
    var phi_5917_: f32;
    var phi_5918_: f32;
    var phi_5919_: f32;
    var phi_5920_: f32;
    var phi_5935_: f32;
    var phi_5938_: f32;
    var phi_5940_: f32;
    var phi_5942_: f32;
    var phi_5944_: u32;
    var phi_5946_: f32;
    var phi_5948_: f32;
    var phi_5985_: f32;
    var phi_5986_: f32;
    var phi_5936_: f32;
    var phi_5939_: f32;
    var phi_5941_: f32;
    var phi_5943_: f32;
    var phi_5945_: u32;
    var phi_5947_: f32;
    var phi_5949_: f32;
    var phi_19422_: bool;
    var phi_6035_: array<f32, 2>;
    var phi_6045_: u32;
    var phi_6092_: vec4<f32>;
    var phi_6104_: vec4<f32>;
    var phi_6124_: bool;
    var phi_6140_: vec4<f32>;
    var phi_6157_: bool;
    var phi_6173_: vec4<f32>;
    var phi_6174_: vec4<f32>;
    var phi_6175_: vec4<f32>;
    var phi_19435_: bool;
    var phi_6740_: vec4<f32>;
    var phi_6741_: vec4<f32>;
    var phi_6742_: vec4<f32>;
    var phi_6743_: vec4<f32>;
    var phi_6744_: vec4<f32>;
    var phi_6745_: vec4<f32>;
    var phi_6746_: vec4<f32>;
    var phi_6747_: vec4<f32>;
    var phi_19434_: bool;
    var phi_6748_: vec4<f32>;
    var phi_6749_: vec4<f32>;
    var phi_6750_: vec4<f32>;
    var phi_6751_: vec4<f32>;
    var phi_6752_: vec4<f32>;
    var phi_6753_: vec4<f32>;
    var phi_6754_: vec4<f32>;
    var phi_6755_: vec4<f32>;
    var phi_19433_: bool;
    var phi_2427_: vec4<f32>;
    var phi_2430_: vec4<f32>;
    var phi_2432_: vec4<f32>;
    var phi_2434_: vec4<f32>;
    var phi_2436_: vec4<f32>;
    var phi_2438_: vec4<f32>;
    var phi_2440_: vec4<f32>;
    var phi_2442_: vec4<f32>;
    var phi_2444_: u32;
    var phi_19432_: bool;
    var phi_6861_: vec4<f32>;
    var phi_6877_: vec4<f32>;
    var phi_6878_: vec4<f32>;
    var local: vec4<f32>;
    var local_1_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_6933_: bool;
    var phi_6949_: bool;
    var phi_6965_: bool;
    var phi_6981_: bool;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var phi_7044_: bool;
    var phi_7060_: bool;
    var phi_7076_: bool;
    var phi_7092_: bool;
    var phi_7099_: vec4<f32>;
    var phi_7110_: bool;
    var phi_7126_: bool;
    var phi_7142_: bool;
    var phi_7158_: bool;
    var phi_7245_: bool;
    var phi_7262_: bool;
    var phi_7279_: bool;
    var phi_7296_: bool;
    var phi_7312_: bool;
    var phi_7328_: bool;
    var phi_7344_: bool;
    var phi_7360_: bool;
    var phi_7420_: bool;
    var phi_7436_: bool;
    var phi_7452_: bool;
    var phi_7468_: bool;
    var phi_7484_: bool;
    var phi_7500_: bool;
    var phi_7516_: bool;
    var phi_7532_: bool;
    var phi_7592_: bool;
    var phi_7608_: bool;
    var phi_7624_: bool;
    var phi_7640_: bool;
    var phi_7651_: bool;
    var phi_7768_: bool;
    var phi_7774_: f32;
    var phi_7775_: f32;
    var phi_7716_: f32;
    var phi_7717_: f32;
    var phi_7776_: f32;
    var phi_7819_: f32;
    var phi_8006_: type_23_;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var phi_8131_: vec4<f32>;
    var phi_8132_: vec4<f32>;
    var phi_8133_: vec4<f32>;
    var phi_8151_: vec4<f32>;
    var phi_8166_: vec4<f32>;
    var phi_8184_: vec4<f32>;
    var phi_8212_: vec4<f32>;
    var phi_8228_: vec4<f32>;
    var phi_8229_: vec4<f32>;
    var phi_8230_: vec4<f32>;
    var phi_8231_: vec4<f32>;
    var phi_8232_: vec4<f32>;
    var phi_8233_: vec4<f32>;
    var phi_6777_: vec4<f32>;
    var phi_6790_: vec4<f32>;
    var phi_6803_: vec4<f32>;
    var phi_6819_: vec4<f32>;
    var phi_6832_: vec4<f32>;
    var phi_6845_: vec4<f32>;
    var phi_6846_: vec4<f32>;
    var phi_6847_: vec4<f32>;
    var phi_6848_: vec4<f32>;
    var phi_8234_: vec4<f32>;
    var phi_8235_: vec4<f32>;
    var phi_8236_: vec4<f32>;
    var phi_8237_: vec4<f32>;
    var phi_8238_: vec4<f32>;
    var phi_8239_: vec4<f32>;
    var phi_8240_: vec4<f32>;
    var phi_8241_: vec4<f32>;
    var phi_8242_: vec4<f32>;
    var phi_8243_: f32;
    var phi_8244_: array<vec4<f32>, 4>;
    var phi_8245_: vec4<f32>;
    var phi_8246_: vec4<f32>;
    var phi_8247_: vec4<f32>;
    var phi_8248_: vec4<f32>;
    var phi_8249_: vec4<f32>;
    var phi_8250_: vec4<f32>;
    var phi_8251_: vec4<f32>;
    var phi_8252_: vec4<f32>;
    var phi_8253_: vec4<f32>;
    var phi_8254_: vec4<f32>;
    var phi_8255_: vec4<f32>;
    var phi_8256_: f32;
    var phi_8257_: array<vec4<f32>, 4>;
    var phi_8258_: vec4<f32>;
    var phi_8259_: vec4<f32>;
    var phi_19535_: bool;
    var phi_8261_: vec4<f32>;
    var phi_8264_: vec4<f32>;
    var phi_8266_: vec4<f32>;
    var phi_8268_: vec4<f32>;
    var phi_8270_: vec4<f32>;
    var phi_8272_: vec4<f32>;
    var phi_8274_: vec4<f32>;
    var phi_8276_: vec4<f32>;
    var phi_8278_: vec4<f32>;
    var phi_8280_: vec4<f32>;
    var phi_8282_: vec4<f32>;
    var phi_8284_: u32;
    var phi_8302_: f32;
    var phi_8419_: bool;
    var phi_8425_: f32;
    var phi_8426_: f32;
    var phi_8367_: f32;
    var phi_8368_: f32;
    var phi_8427_: f32;
    var phi_8438_: f32;
    var phi_8555_: bool;
    var phi_8561_: f32;
    var phi_8562_: f32;
    var phi_8503_: f32;
    var phi_8504_: f32;
    var phi_8563_: f32;
    var phi_8574_: f32;
    var phi_8692_: bool;
    var phi_8698_: f32;
    var phi_8699_: f32;
    var phi_8640_: f32;
    var phi_8641_: f32;
    var phi_8700_: f32;
    var phi_8711_: f32;
    var phi_8829_: bool;
    var phi_8835_: f32;
    var phi_8836_: f32;
    var phi_8777_: f32;
    var phi_8778_: f32;
    var phi_8837_: f32;
    var phi_8848_: f32;
    var phi_8965_: bool;
    var phi_8971_: f32;
    var phi_8972_: f32;
    var phi_8913_: f32;
    var phi_8914_: f32;
    var phi_8973_: f32;
    var phi_8987_: f32;
    var phi_8988_: f32;
    var phi_9002_: f32;
    var phi_9003_: f32;
    var phi_9121_: bool;
    var phi_9127_: f32;
    var phi_9128_: f32;
    var phi_9069_: f32;
    var phi_9070_: f32;
    var phi_9129_: f32;
    var phi_9247_: bool;
    var phi_9253_: f32;
    var phi_9254_: f32;
    var phi_9195_: f32;
    var phi_9196_: f32;
    var phi_9255_: f32;
    var phi_9264_: bool;
    var phi_9301_: bool;
    var phi_9418_: bool;
    var phi_9424_: f32;
    var phi_9425_: f32;
    var phi_9366_: f32;
    var phi_9367_: f32;
    var phi_9426_: f32;
    var phi_9439_: bool;
    var phi_9556_: bool;
    var phi_9562_: f32;
    var phi_9563_: f32;
    var phi_9504_: f32;
    var phi_9505_: f32;
    var phi_9564_: f32;
    var phi_9594_: f32;
    var phi_9605_: f32;
    var phi_9616_: f32;
    var phi_9635_: type_20_;
    var phi_9662_: vec4<f32>;
    var phi_9666_: array<f32, 2>;
    var phi_9811_: type_20_;
    var phi_9812_: type_20_;
    var phi_9918_: type_20_;
    var phi_9920_: u32;
    var phi_9923_: type_20_;
    var phi_10024_: type_20_;
    var phi_10026_: type_20_;
    var phi_10027_: bool;
    var phi_10031_: type_20_;
    var phi_10084_: type_20_;
    var phi_9921_: u32;
    var phi_9924_: type_20_;
    var phi_19468_: bool;
    var phi_10142_: type_20_;
    var phi_10193_: type_20_;
    var phi_10304_: f32;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var phi_10315_: f32;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var phi_10326_: f32;
    var phi_10337_: f32;
    var phi_10348_: f32;
    var phi_10359_: f32;
    var phi_10417_: f32;
    var phi_10422_: f32;
    var phi_10431_: type_24_;
    var phi_10451_: vec4<f32>;
    var phi_10463_: vec4<f32>;
    var phi_10475_: vec4<f32>;
    var phi_10495_: vec4<f32>;
    var phi_10515_: vec4<f32>;
    var phi_10535_: vec4<f32>;
    var phi_10555_: vec4<f32>;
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
    var phi_10587_: vec4<f32>;
    var phi_10588_: vec4<f32>;
    var phi_10589_: vec4<f32>;
    var phi_10590_: vec4<f32>;
    var phi_10591_: vec4<f32>;
    var phi_10608_: f32;
    var phi_10609_: f32;
    var phi_10623_: f32;
    var phi_10624_: f32;
    var phi_10742_: bool;
    var phi_10748_: f32;
    var phi_10749_: f32;
    var phi_10690_: f32;
    var phi_10691_: f32;
    var phi_10750_: f32;
    var phi_10868_: bool;
    var phi_10874_: f32;
    var phi_10875_: f32;
    var phi_10816_: f32;
    var phi_10817_: f32;
    var phi_10876_: f32;
    var phi_10885_: bool;
    var phi_10922_: bool;
    var phi_11039_: bool;
    var phi_11045_: f32;
    var phi_11046_: f32;
    var phi_10987_: f32;
    var phi_10988_: f32;
    var phi_11047_: f32;
    var phi_11060_: bool;
    var phi_11177_: bool;
    var phi_11183_: f32;
    var phi_11184_: f32;
    var phi_11125_: f32;
    var phi_11126_: f32;
    var phi_11185_: f32;
    var phi_11215_: f32;
    var phi_11226_: f32;
    var phi_11237_: f32;
    var phi_11256_: type_20_;
    var phi_11283_: vec4<f32>;
    var phi_11287_: array<f32, 2>;
    var phi_11432_: type_20_;
    var phi_11433_: type_20_;
    var phi_11539_: type_20_;
    var phi_11541_: u32;
    var phi_11544_: type_20_;
    var phi_11645_: type_20_;
    var phi_11647_: type_20_;
    var phi_11648_: bool;
    var phi_11652_: type_20_;
    var phi_11705_: type_20_;
    var phi_11542_: u32;
    var phi_11545_: type_20_;
    var phi_19758_: bool;
    var phi_11763_: type_20_;
    var phi_11814_: type_20_;
    var phi_11925_: f32;
    var local_32_: vec4<f32>;
    var local_33_: vec4<f32>;
    var local_34_: vec4<f32>;
    var local_35_: vec4<f32>;
    var phi_11936_: f32;
    var local_36_: vec4<f32>;
    var local_37_: vec4<f32>;
    var local_38_: vec4<f32>;
    var local_39_: vec4<f32>;
    var phi_11947_: f32;
    var phi_11958_: f32;
    var phi_11969_: f32;
    var phi_11980_: f32;
    var phi_12038_: f32;
    var phi_12043_: f32;
    var phi_12052_: type_24_;
    var phi_12072_: vec4<f32>;
    var phi_12084_: vec4<f32>;
    var phi_12096_: vec4<f32>;
    var phi_12116_: vec4<f32>;
    var phi_12136_: vec4<f32>;
    var phi_12156_: vec4<f32>;
    var phi_12176_: vec4<f32>;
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
    var phi_12208_: vec4<f32>;
    var phi_12209_: vec4<f32>;
    var phi_12210_: vec4<f32>;
    var phi_12211_: vec4<f32>;
    var phi_12212_: vec4<f32>;
    var phi_19881_: bool;
    var phi_12213_: vec4<f32>;
    var phi_12214_: vec4<f32>;
    var phi_12215_: vec4<f32>;
    var phi_12216_: vec4<f32>;
    var phi_12217_: vec4<f32>;
    var phi_12218_: vec4<f32>;
    var phi_12219_: vec4<f32>;
    var phi_12220_: vec4<f32>;
    var phi_19880_: bool;
    var phi_8262_: vec4<f32>;
    var phi_8265_: vec4<f32>;
    var phi_8267_: vec4<f32>;
    var phi_8269_: vec4<f32>;
    var phi_8271_: vec4<f32>;
    var phi_8273_: vec4<f32>;
    var phi_8275_: vec4<f32>;
    var phi_8277_: vec4<f32>;
    var phi_8279_: vec4<f32>;
    var phi_8281_: vec4<f32>;
    var phi_8283_: vec4<f32>;
    var phi_8285_: u32;
    var phi_19879_: bool;
    var local_40_: vec4<f32>;
    var phi_12775_: bool;
    var local_41_: vec4<f32>;
    var phi_12792_: bool;
    var local_42_: vec4<f32>;
    var phi_12809_: bool;
    var local_43_: vec4<f32>;
    var phi_12826_: bool;
    var local_44_: vec4<f32>;
    var phi_12858_: bool;
    var local_45_: vec4<f32>;
    var phi_12875_: bool;
    var local_46_: vec4<f32>;
    var phi_12892_: bool;
    var local_47_: vec4<f32>;
    var phi_12909_: bool;
    var phi_12397_: bool;
    var phi_12414_: bool;
    var phi_12431_: bool;
    var phi_12448_: bool;
    var phi_12465_: bool;
    var phi_12482_: bool;
    var local_48_: vec4<f32>;
    var local_49_: vec4<f32>;
    var local_50_: vec4<f32>;
    var local_51_: vec4<f32>;
    var local_52_: vec4<f32>;
    var local_53_: vec4<f32>;
    var local_54_: vec4<f32>;
    var local_55_: vec4<f32>;
    var phi_12602_: bool;
    var phi_12620_: bool;
    var phi_12638_: bool;
    var phi_12656_: bool;
    var phi_12675_: bool;
    var phi_12693_: bool;
    var phi_12248_: bool;
    var phi_12265_: bool;
    var phi_12282_: bool;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;
    var local_58_: vec4<f32>;
    var local_59_: vec4<f32>;
    var phi_12313_: bool;
    var phi_12344_: bool;
    var phi_12375_: bool;
    var local_60_: vec4<f32>;
    var local_61_: vec4<f32>;
    var local_62_: vec4<f32>;
    var phi_12731_: type_25_;
    var phi_12926_: vec4<f32>;
    var phi_12927_: vec4<f32>;
    var phi_12928_: vec4<f32>;
    var phi_12929_: vec4<f32>;
    var phi_12930_: vec4<f32>;
    var phi_12931_: vec4<f32>;
    var local_63_: vec4<f32>;
    var phi_13111_: bool;
    var local_64_: vec4<f32>;
    var phi_13128_: bool;
    var local_65_: vec4<f32>;
    var phi_13145_: bool;
    var local_66_: vec4<f32>;
    var phi_13162_: bool;
    var local_67_: vec4<f32>;
    var phi_13191_: bool;
    var local_68_: vec4<f32>;
    var phi_13208_: bool;
    var local_69_: vec4<f32>;
    var phi_13225_: bool;
    var local_70_: vec4<f32>;
    var phi_13242_: bool;
    var local_71_: vec4<f32>;
    var phi_13271_: bool;
    var local_72_: vec4<f32>;
    var phi_13288_: bool;
    var local_73_: vec4<f32>;
    var phi_13305_: bool;
    var local_74_: vec4<f32>;
    var phi_13322_: bool;
    var local_75_: vec4<f32>;
    var phi_13351_: bool;
    var local_76_: vec4<f32>;
    var phi_13368_: bool;
    var local_77_: vec4<f32>;
    var phi_13385_: bool;
    var local_78_: vec4<f32>;
    var phi_13402_: bool;
    var local_79_: vec4<f32>;
    var phi_12952_: bool;
    var local_80_: vec4<f32>;
    var phi_12969_: bool;
    var local_81_: vec4<f32>;
    var phi_12986_: bool;
    var local_82_: vec4<f32>;
    var phi_13003_: bool;
    var local_83_: vec4<f32>;
    var phi_13032_: bool;
    var local_84_: vec4<f32>;
    var phi_13049_: bool;
    var local_85_: vec4<f32>;
    var phi_13066_: bool;
    var local_86_: vec4<f32>;
    var phi_13083_: bool;
    var phi_13419_: vec4<f32>;
    var phi_13420_: vec4<f32>;
    var phi_13421_: vec4<f32>;
    var phi_13422_: vec4<f32>;
    var phi_13423_: vec4<f32>;
    var phi_13424_: vec4<f32>;
    var local_87_: vec4<f32>;
    var local_88_: vec4<f32>;
    var local_89_: vec4<f32>;
    var local_90_: vec4<f32>;
    var phi_13444_: bool;
    var phi_13460_: bool;
    var phi_13476_: bool;
    var phi_13492_: bool;
    var phi_13507_: array<f32, 4>;
    var phi_13540_: u32;
    var phi_13541_: u32;
    var phi_19908_: bool;
    var phi_13641_: bool;
    var phi_13659_: bool;
    var phi_13677_: bool;
    var phi_13695_: bool;
    var local_91_: vec4<f32>;
    var local_92_: vec4<f32>;
    var local_93_: vec4<f32>;
    var local_94_: vec4<f32>;
    var phi_13732_: bool;
    var phi_13748_: bool;
    var phi_13764_: bool;
    var phi_13780_: bool;
    var phi_13795_: array<f32, 4>;
    var phi_13828_: u32;
    var phi_13829_: u32;
    var phi_20038_: bool;
    var phi_13929_: bool;
    var phi_13947_: bool;
    var phi_13965_: bool;
    var phi_13983_: bool;
    var local_95_: vec4<f32>;
    var local_96_: vec4<f32>;
    var local_97_: vec4<f32>;
    var local_98_: vec4<f32>;
    var phi_14023_: bool;
    var phi_14039_: bool;
    var phi_14055_: bool;
    var phi_14071_: bool;
    var phi_14086_: array<f32, 4>;
    var phi_14119_: u32;
    var phi_14120_: u32;
    var phi_20061_: bool;
    var phi_14220_: bool;
    var phi_14238_: bool;
    var phi_14256_: bool;
    var phi_14274_: bool;
    var local_99_: vec4<f32>;
    var local_100_: vec4<f32>;
    var local_101_: vec4<f32>;
    var local_102_: vec4<f32>;
    var phi_14311_: bool;
    var phi_14327_: bool;
    var phi_14343_: bool;
    var phi_14359_: bool;
    var phi_14374_: array<f32, 4>;
    var phi_14407_: u32;
    var phi_14408_: u32;
    var phi_20084_: bool;
    var phi_14508_: bool;
    var phi_14526_: bool;
    var phi_14544_: bool;
    var phi_14562_: bool;
    var local_103_: vec4<f32>;
    var local_104_: vec4<f32>;
    var local_105_: vec4<f32>;
    var local_106_: vec4<f32>;
    var phi_14599_: bool;
    var phi_14615_: bool;
    var phi_14631_: bool;
    var phi_14647_: bool;
    var phi_14662_: array<f32, 4>;
    var phi_14695_: u32;
    var phi_14696_: u32;
    var phi_20107_: bool;
    var phi_14796_: bool;
    var phi_14814_: bool;
    var phi_14832_: bool;
    var phi_14850_: bool;
    var phi_20143_: bool;
    var phi_14891_: bool;
    var phi_14907_: bool;
    var phi_14923_: bool;
    var phi_14939_: bool;
    var phi_14954_: array<f32, 4>;
    var phi_14987_: u32;
    var phi_14988_: u32;
    var phi_20130_: bool;
    var phi_15088_: bool;
    var phi_15106_: bool;
    var phi_15124_: bool;
    var phi_15142_: bool;
    var phi_15179_: bool;
    var phi_15195_: bool;
    var phi_15211_: bool;
    var phi_15227_: bool;
    var phi_15242_: array<f32, 4>;
    var phi_15275_: u32;
    var phi_15276_: u32;
    var phi_20154_: bool;
    var phi_15376_: bool;
    var phi_15394_: bool;
    var phi_15412_: bool;
    var phi_15430_: bool;
    var phi_15467_: bool;
    var phi_15483_: bool;
    var phi_15499_: bool;
    var phi_15515_: bool;
    var phi_15530_: array<f32, 4>;
    var phi_15563_: u32;
    var phi_15564_: u32;
    var phi_20177_: bool;
    var phi_15664_: bool;
    var phi_15682_: bool;
    var phi_15700_: bool;
    var phi_15718_: bool;
    var phi_15756_: bool;
    var phi_15772_: bool;
    var phi_15788_: bool;
    var phi_15804_: bool;
    var phi_15819_: array<f32, 4>;
    var phi_15852_: u32;
    var phi_15853_: u32;
    var phi_20200_: bool;
    var phi_15953_: bool;
    var phi_15971_: bool;
    var phi_15989_: bool;
    var phi_16007_: bool;
    var phi_16045_: bool;
    var phi_16061_: bool;
    var phi_16077_: bool;
    var phi_16093_: bool;
    var phi_16108_: array<f32, 4>;
    var phi_16141_: u32;
    var phi_16142_: u32;
    var phi_20223_: bool;
    var phi_16242_: bool;
    var phi_16260_: bool;
    var phi_16278_: bool;
    var phi_16296_: bool;
    var phi_16334_: bool;
    var phi_16350_: bool;
    var phi_16366_: bool;
    var phi_16382_: bool;
    var phi_16397_: array<f32, 4>;
    var phi_16430_: u32;
    var phi_16431_: u32;
    var phi_20246_: bool;
    var phi_16531_: bool;
    var phi_16549_: bool;
    var phi_16567_: bool;
    var phi_16585_: bool;
    var phi_16623_: bool;
    var phi_16639_: bool;
    var phi_16655_: bool;
    var phi_16671_: bool;
    var phi_16686_: array<f32, 4>;
    var phi_16719_: u32;
    var phi_16720_: u32;
    var phi_20269_: bool;
    var phi_16820_: bool;
    var phi_16838_: bool;
    var phi_16856_: bool;
    var phi_16874_: bool;
    var phi_16907_: bool;
    var phi_16970_: array<f32, 4>;
    var phi_17003_: u32;
    var phi_17004_: u32;
    var phi_20292_: bool;
    var phi_17104_: bool;
    var phi_17122_: bool;
    var phi_17140_: bool;
    var phi_17158_: bool;
    var phi_20328_: bool;
    var phi_17199_: bool;
    var phi_17215_: bool;
    var phi_17231_: bool;
    var phi_17247_: bool;
    var phi_17262_: array<f32, 4>;
    var phi_17295_: u32;
    var phi_17296_: u32;
    var phi_20315_: bool;
    var phi_17396_: bool;
    var phi_17414_: bool;
    var phi_17432_: bool;
    var phi_17450_: bool;
    var phi_17487_: bool;
    var phi_17503_: bool;
    var phi_17519_: bool;
    var phi_17535_: bool;
    var phi_17550_: array<f32, 4>;
    var phi_17583_: u32;
    var phi_17584_: u32;
    var phi_20339_: bool;
    var phi_17684_: bool;
    var phi_17702_: bool;
    var phi_17720_: bool;
    var phi_17738_: bool;
    var phi_17775_: bool;
    var phi_17791_: bool;
    var phi_17807_: bool;
    var phi_17823_: bool;
    var phi_17838_: array<f32, 4>;
    var phi_17871_: u32;
    var phi_17872_: u32;
    var phi_20362_: bool;
    var phi_17972_: bool;
    var phi_17990_: bool;
    var phi_18008_: bool;
    var phi_18026_: bool;
    var phi_18063_: bool;
    var phi_18079_: bool;
    var phi_18095_: bool;
    var phi_18111_: bool;
    var phi_18126_: array<f32, 4>;
    var phi_18159_: u32;
    var phi_18160_: u32;
    var phi_20385_: bool;
    var phi_18260_: bool;
    var phi_18278_: bool;
    var phi_18296_: bool;
    var phi_18314_: bool;
    var phi_18351_: bool;
    var phi_18367_: bool;
    var phi_18383_: bool;
    var phi_18399_: bool;
    var phi_18414_: array<f32, 4>;
    var phi_18447_: u32;
    var phi_18448_: u32;
    var phi_20408_: bool;
    var phi_18548_: bool;
    var phi_18566_: bool;
    var phi_18584_: bool;
    var phi_18602_: bool;
    var phi_18639_: bool;
    var phi_18655_: bool;
    var phi_18671_: bool;
    var phi_18687_: bool;
    var phi_18702_: array<f32, 4>;
    var phi_18735_: u32;
    var phi_18736_: u32;
    var phi_20431_: bool;
    var phi_18836_: bool;
    var phi_18854_: bool;
    var phi_18872_: bool;
    var phi_18890_: bool;
    var phi_182_: vec4<f32>;
    var phi_195_: vec4<f32>;
    var phi_208_: vec4<f32>;
    var phi_221_: vec4<f32>;
    var phi_234_: vec4<f32>;
    var phi_247_: vec4<f32>;
    var phi_260_: vec4<f32>;
    var phi_273_: vec4<f32>;
    var phi_20472_: bool;
    var phi_279_: vec4<f32>;
    var phi_282_: vec4<f32>;
    var phi_284_: vec4<f32>;
    var phi_286_: vec4<f32>;
    var phi_288_: u32;
    var phi_20471_: bool;
    var phi_297_: vec4<f32>;
    var phi_300_: vec4<f32>;
    var phi_302_: vec4<f32>;
    var phi_304_: vec4<f32>;
    var phi_306_: u32;
    var phi_338_: vec4<f32>;
    var phi_351_: vec4<f32>;
    var phi_360_: type_20_;
    var phi_398_: f32;
    var phi_409_: f32;
    var phi_375_: f32;
    var phi_386_: f32;
    var phi_411_: array<f32, 2>;
    var phi_556_: type_20_;
    var phi_557_: type_20_;
    var phi_663_: type_20_;
    var phi_665_: u32;
    var phi_668_: type_20_;
    var phi_769_: type_20_;
    var phi_771_: type_20_;
    var phi_772_: bool;
    var phi_776_: type_20_;
    var phi_829_: type_20_;
    var phi_666_: u32;
    var phi_669_: type_20_;
    var phi_20454_: bool;
    var phi_887_: type_20_;
    var phi_938_: type_20_;
    var phi_1030_: vec4<f32>;
    var phi_1044_: bool;
    var phi_1060_: bool;
    var phi_1161_: bool;
    var phi_1177_: vec4<f32>;
    var phi_1188_: bool;
    var phi_1204_: vec4<f32>;
    var phi_1107_: bool;
    var phi_1123_: vec4<f32>;
    var phi_1134_: bool;
    var phi_1150_: vec4<f32>;
    var phi_1205_: vec4<f32>;
    var phi_1206_: vec4<f32>;
    var phi_1207_: vec4<f32>;
    var phi_1208_: vec4<f32>;
    var phi_1209_: vec4<f32>;
    var phi_1210_: vec4<f32>;
    var phi_1211_: vec4<f32>;
    var phi_1212_: vec4<f32>;
    var phi_20485_: bool;
    var phi_298_: vec4<f32>;
    var phi_301_: vec4<f32>;
    var phi_303_: vec4<f32>;
    var phi_305_: vec4<f32>;
    var phi_307_: u32;
    var phi_20484_: bool;
    var phi_20510_: bool;
    var phi_280_: vec4<f32>;
    var phi_283_: vec4<f32>;
    var phi_285_: vec4<f32>;
    var phi_287_: vec4<f32>;
    var phi_289_: u32;
    var phi_20509_: bool;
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
            let _e88_ = wg_id_1_;
            let _e89_ = local_id_1_;
            let _e90_ = sg_lid_1_;
            let _e92_ = arrayLength((&inputs.member));
            let _e94_ = arrayLength((&mod_inputs.member));
            let _e96_ = arrayLength((&stage_params.member));
            let _e98_ = arrayLength((&tile_checkpoints.member));
            let _e100_ = arrayLength((&upstream_adjs.member));
            let _e102_ = arrayLength((&downstream_adjs.member));
            let _e104_ = arrayLength((&param_grads.member));
            let _e106_ = arrayLength((&tile_adj_boundaries.member));
            let _e108_ = (_e89_.x & 255u);
            let _e113_ = uniforms.member.member_2_;
            let _e116_ = uniforms.member.member_3_;
            let _e119_ = uniforms.member.member;
            let _e122_ = uniforms.member.member_1_;
            if (_e88_.y >= _e113_) {
            } else {
                if (_e88_.z >= _e116_) {
                } else {
                    if (_e122_ == 0u) {
                    } else {
                        if (_e119_ == 0u) {
                        } else {
                            let _e128_ = ((_e88_.z * _e113_) + _e88_.y);
                            let _e129_ = (_e116_ * _e113_);
                            let _e132_ = uniforms.member.member_7_;
                            let _e134_ = ((_e132_ & 1u) != 0u);
                            let _e137_ = uniforms.member.member_5_;
                            if (_e137_ == 1u) {
                                let _e9474_ = (_e128_ * 8u);
                                let _e9475_ = (_e9474_ < _e106_);
                                if _e9475_ {
                                    if _e9475_ {
                                    } else {
                                        break;
                                    }
                                    let _e9478_ = tile_adj_boundaries.member[_e9474_];
                                    phi_182_ = _e9478_;
                                } else {
                                    phi_182_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9480_ = phi_182_;
                                let _e9481_ = (_e9474_ + 1u);
                                let _e9482_ = (_e9481_ < _e106_);
                                if _e9482_ {
                                    if _e9482_ {
                                    } else {
                                        break;
                                    }
                                    let _e9485_ = tile_adj_boundaries.member[_e9481_];
                                    phi_195_ = _e9485_;
                                } else {
                                    phi_195_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9487_ = phi_195_;
                                let _e9488_ = (_e9474_ + 2u);
                                let _e9489_ = (_e9488_ < _e106_);
                                if _e9489_ {
                                    if _e9489_ {
                                    } else {
                                        break;
                                    }
                                    let _e9492_ = tile_adj_boundaries.member[_e9488_];
                                    phi_208_ = _e9492_;
                                } else {
                                    phi_208_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9494_ = phi_208_;
                                let _e9495_ = (_e9474_ + 3u);
                                let _e9496_ = (_e9495_ < _e106_);
                                if _e9496_ {
                                    if _e9496_ {
                                    } else {
                                        break;
                                    }
                                    let _e9499_ = tile_adj_boundaries.member[_e9495_];
                                    phi_221_ = _e9499_;
                                } else {
                                    phi_221_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9501_ = phi_221_;
                                let _e9502_ = (_e9474_ + 4u);
                                let _e9503_ = (_e9502_ < _e106_);
                                if _e9503_ {
                                    if _e9503_ {
                                    } else {
                                        break;
                                    }
                                    let _e9506_ = tile_adj_boundaries.member[_e9502_];
                                    phi_234_ = _e9506_;
                                } else {
                                    phi_234_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9508_ = phi_234_;
                                let _e9509_ = (_e9474_ + 5u);
                                let _e9510_ = (_e9509_ < _e106_);
                                if _e9510_ {
                                    if _e9510_ {
                                    } else {
                                        break;
                                    }
                                    let _e9513_ = tile_adj_boundaries.member[_e9509_];
                                    phi_247_ = _e9513_;
                                } else {
                                    phi_247_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9515_ = phi_247_;
                                let _e9516_ = (_e9474_ + 6u);
                                let _e9517_ = (_e9516_ < _e106_);
                                if _e9517_ {
                                    if _e9517_ {
                                    } else {
                                        break;
                                    }
                                    let _e9520_ = tile_adj_boundaries.member[_e9516_];
                                    phi_260_ = _e9520_;
                                } else {
                                    phi_260_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9522_ = phi_260_;
                                let _e9523_ = (_e9474_ + 7u);
                                let _e9524_ = (_e9523_ < _e106_);
                                if _e9524_ {
                                    if _e9524_ {
                                    } else {
                                        break;
                                    }
                                    let _e9527_ = tile_adj_boundaries.member[_e9523_];
                                    phi_273_ = _e9527_;
                                } else {
                                    phi_273_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e9529_ = phi_273_;
                                phi_20472_ = false;
                                phi_279_ = _e9529_;
                                phi_282_ = _e9522_;
                                phi_284_ = _e9515_;
                                phi_286_ = _e9508_;
                                phi_288_ = 0u;
                                loop {
                                    let _e9532_ = phi_20472_;
                                    let _e9534_ = phi_279_;
                                    let _e9536_ = phi_282_;
                                    let _e9538_ = phi_284_;
                                    let _e9540_ = phi_286_;
                                    let _e9542_ = phi_288_;
                                    local_107_ = _e9540_;
                                    local_108_ = _e9538_;
                                    local_109_ = _e9536_;
                                    local_110_ = _e9534_;
                                    let _e9543_ = (_e9542_ < select(2u, 1u, _e134_));
                                    if _e9543_ {
                                        phi_20471_ = _e9532_;
                                        phi_297_ = _e9534_;
                                        phi_300_ = _e9536_;
                                        phi_302_ = _e9538_;
                                        phi_304_ = _e9540_;
                                        phi_306_ = 0u;
                                        loop {
                                            let _e9545_ = phi_20471_;
                                            let _e9547_ = phi_297_;
                                            let _e9549_ = phi_300_;
                                            let _e9551_ = phi_302_;
                                            let _e9553_ = phi_304_;
                                            let _e9555_ = phi_306_;
                                            local_111_ = _e9547_;
                                            local_112_ = _e9549_;
                                            local_113_ = _e9551_;
                                            local_114_ = _e9553_;
                                            let _e9556_ = (_e9555_ < 4u);
                                            if _e9556_ {
                                                let _e9557_ = (_e108_ < _e122_);
                                                if _e9557_ {
                                                    let _e9566_ = (((_e129_ * 8u) + (((_e128_ * _e122_) + _e108_) * 16u)) + (((_e9542_ * 4u) + _e9555_) * 2u));
                                                    let _e9567_ = (_e9566_ < _e106_);
                                                    if _e9567_ {
                                                        if _e9567_ {
                                                        } else {
                                                            phi_20484_ = true;
                                                            break;
                                                        }
                                                        let _e9570_ = tile_adj_boundaries.member[_e9566_];
                                                        phi_338_ = _e9570_;
                                                    } else {
                                                        phi_338_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e9572_ = phi_338_;
                                                    let _e9573_ = (_e9566_ + 1u);
                                                    let _e9574_ = (_e9573_ < _e106_);
                                                    if _e9574_ {
                                                        if _e9574_ {
                                                        } else {
                                                            phi_20484_ = true;
                                                            break;
                                                        }
                                                        let _e9577_ = tile_adj_boundaries.member[_e9573_];
                                                        phi_351_ = _e9577_;
                                                    } else {
                                                        phi_351_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e9579_ = phi_351_;
                                                    phi_360_ = type_20_(_e9572_.x, _e9572_.y, _e9572_.z, _e9572_.w, _e9579_.x, _e9579_.y);
                                                } else {
                                                    phi_360_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9588_ = phi_360_;
                                                let _e9589_ = (_e9542_ == 0u);
                                                if _e9589_ {
                                                    let _e9606_ = (_e9555_ & 3u);
                                                    switch bitcast<i32>(_e9606_) {
                                                        case 0: {
                                                            phi_375_ = _e9480_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_375_ = _e9480_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_375_ = _e9480_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_375_ = _e9480_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9613_ = phi_375_;
                                                    switch bitcast<i32>(_e9606_) {
                                                        case 0: {
                                                            phi_386_ = _e9487_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_386_ = _e9487_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_386_ = _e9487_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_386_ = _e9487_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9620_ = phi_386_;
                                                    phi_411_ = array<f32, 2>(_e9613_, _e9620_);
                                                } else {
                                                    let _e9590_ = (_e9555_ & 3u);
                                                    switch bitcast<i32>(_e9590_) {
                                                        case 0: {
                                                            phi_398_ = _e9494_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_398_ = _e9494_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_398_ = _e9494_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_398_ = _e9494_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9597_ = phi_398_;
                                                    switch bitcast<i32>(_e9590_) {
                                                        case 0: {
                                                            phi_409_ = _e9501_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_409_ = _e9501_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_409_ = _e9501_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_409_ = _e9501_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e9604_ = phi_409_;
                                                    phi_411_ = array<f32, 2>(_e9597_, _e9604_);
                                                }
                                                let _e9623_ = phi_411_;
                                                let _e9624_ = (_e108_ & 255u);
                                                let _e9626_ = (_e9624_ >> bitcast<u32>(1i));
                                                let _e9628_ = ((_e9624_ & 1u) != 0u);
                                                if _e9628_ {
                                                    let _e9629_ = (_e9626_ & 127u);
                                                    if (_e9629_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9629_] = _e9588_.member;
                                                    let _e9634_ = (128u + _e9629_);
                                                    if (_e9634_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9634_] = _e9588_.member_1_;
                                                    let _e9638_ = (256u + _e9629_);
                                                    if (_e9638_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9638_] = _e9588_.member_2_;
                                                    let _e9642_ = (384u + _e9629_);
                                                    if (_e9642_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9642_] = _e9588_.member_3_;
                                                    let _e9646_ = (512u + _e9629_);
                                                    if (_e9646_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9646_] = _e9588_.member_4_;
                                                    let _e9650_ = (640u + _e9629_);
                                                    if (_e9650_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9650_] = _e9588_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e9628_ {
                                                    phi_556_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_557_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e9653_ = (_e9626_ & 127u);
                                                    if (_e9653_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9656_ = scan_scratch[_e9653_];
                                                    let _e9657_ = (128u + _e9653_);
                                                    if (_e9657_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9660_ = scan_scratch[_e9657_];
                                                    let _e9661_ = (256u + _e9653_);
                                                    if (_e9661_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9664_ = scan_scratch[_e9661_];
                                                    let _e9665_ = (384u + _e9653_);
                                                    if (_e9665_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9668_ = scan_scratch[_e9665_];
                                                    let _e9669_ = (512u + _e9653_);
                                                    if (_e9669_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9672_ = scan_scratch[_e9669_];
                                                    let _e9673_ = (640u + _e9653_);
                                                    if (_e9673_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9676_ = scan_scratch[_e9673_];
                                                    phi_556_ = type_20_(((_e9588_.member * _e9656_) + (_e9588_.member_1_ * _e9664_)), ((_e9588_.member * _e9660_) + (_e9588_.member_1_ * _e9668_)), ((_e9588_.member_2_ * _e9656_) + (_e9588_.member_3_ * _e9664_)), ((_e9588_.member_2_ * _e9660_) + (_e9588_.member_3_ * _e9668_)), (((_e9588_.member * _e9672_) + (_e9588_.member_1_ * _e9676_)) + _e9588_.member_4_), (((_e9588_.member_2_ * _e9672_) + (_e9588_.member_3_ * _e9676_)) + _e9588_.member_5_));
                                                    phi_557_ = type_20_(_e9656_, _e9660_, _e9664_, _e9668_, _e9672_, _e9676_);
                                                }
                                                let _e9706_ = phi_556_;
                                                let _e9708_ = phi_557_;
                                                workgroupBarrier();
                                                if _e9628_ {
                                                } else {
                                                    let _e9709_ = (_e9626_ & 127u);
                                                    if (_e9709_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9709_] = _e9706_.member;
                                                    let _e9714_ = (128u + _e9709_);
                                                    if (_e9714_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9714_] = _e9706_.member_1_;
                                                    let _e9718_ = (256u + _e9709_);
                                                    if (_e9718_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9718_] = _e9706_.member_2_;
                                                    let _e9722_ = (384u + _e9709_);
                                                    if (_e9722_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9722_] = _e9706_.member_3_;
                                                    let _e9726_ = (512u + _e9709_);
                                                    if (_e9726_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9726_] = _e9706_.member_4_;
                                                    let _e9730_ = (640u + _e9709_);
                                                    if (_e9730_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e9730_] = _e9706_.member_5_;
                                                }
                                                workgroupBarrier();
                                                let _e9733_ = (_e9624_ < 128u);
                                                if _e9733_ {
                                                    let _e9734_ = (_e9624_ & 127u);
                                                    if (_e9734_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9737_ = scan_scratch[_e9734_];
                                                    let _e9738_ = (128u + _e9734_);
                                                    if (_e9738_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9741_ = scan_scratch[_e9738_];
                                                    let _e9742_ = (256u + _e9734_);
                                                    if (_e9742_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9745_ = scan_scratch[_e9742_];
                                                    let _e9746_ = (384u + _e9734_);
                                                    if (_e9746_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9749_ = scan_scratch[_e9746_];
                                                    let _e9750_ = (512u + _e9734_);
                                                    if (_e9750_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9753_ = scan_scratch[_e9750_];
                                                    let _e9754_ = (640u + _e9734_);
                                                    if (_e9754_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9757_ = scan_scratch[_e9754_];
                                                    phi_663_ = type_20_(_e9737_, _e9741_, _e9745_, _e9749_, _e9753_, _e9757_);
                                                } else {
                                                    phi_663_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9760_ = phi_663_;
                                                phi_665_ = 1u;
                                                phi_668_ = _e9760_;
                                                loop {
                                                    let _e9762_ = phi_665_;
                                                    let _e9764_ = phi_668_;
                                                    let _e9765_ = (_e9762_ < 128u);
                                                    if _e9765_ {
                                                        if _e9733_ {
                                                            let _e9766_ = (_e9624_ + _e9762_);
                                                            let _e9767_ = (_e9766_ < 128u);
                                                            if _e9767_ {
                                                                let _e9768_ = (_e9766_ & 127u);
                                                                if (_e9768_ < 1024u) {
                                                                } else {
                                                                    phi_20454_ = true;
                                                                    break;
                                                                }
                                                                let _e9771_ = scan_scratch[_e9768_];
                                                                let _e9772_ = (128u + _e9768_);
                                                                if (_e9772_ < 1024u) {
                                                                } else {
                                                                    phi_20454_ = true;
                                                                    break;
                                                                }
                                                                let _e9775_ = scan_scratch[_e9772_];
                                                                let _e9776_ = (256u + _e9768_);
                                                                if (_e9776_ < 1024u) {
                                                                } else {
                                                                    phi_20454_ = true;
                                                                    break;
                                                                }
                                                                let _e9779_ = scan_scratch[_e9776_];
                                                                let _e9780_ = (384u + _e9768_);
                                                                if (_e9780_ < 1024u) {
                                                                } else {
                                                                    phi_20454_ = true;
                                                                    break;
                                                                }
                                                                let _e9783_ = scan_scratch[_e9780_];
                                                                let _e9784_ = (512u + _e9768_);
                                                                if (_e9784_ < 1024u) {
                                                                } else {
                                                                    phi_20454_ = true;
                                                                    break;
                                                                }
                                                                let _e9787_ = scan_scratch[_e9784_];
                                                                let _e9788_ = (640u + _e9768_);
                                                                if (_e9788_ < 1024u) {
                                                                } else {
                                                                    phi_20454_ = true;
                                                                    break;
                                                                }
                                                                let _e9791_ = scan_scratch[_e9788_];
                                                                phi_769_ = type_20_(((_e9764_.member * _e9771_) + (_e9764_.member_1_ * _e9779_)), ((_e9764_.member * _e9775_) + (_e9764_.member_1_ * _e9783_)), ((_e9764_.member_2_ * _e9771_) + (_e9764_.member_3_ * _e9779_)), ((_e9764_.member_2_ * _e9775_) + (_e9764_.member_3_ * _e9783_)), (((_e9764_.member * _e9787_) + (_e9764_.member_1_ * _e9791_)) + _e9764_.member_4_), (((_e9764_.member_2_ * _e9787_) + (_e9764_.member_3_ * _e9791_)) + _e9764_.member_5_));
                                                            } else {
                                                                phi_769_ = type_20_();
                                                            }
                                                            let _e9820_ = phi_769_;
                                                            phi_771_ = _e9820_;
                                                            phi_772_ = select(true, false, _e9767_);
                                                        } else {
                                                            phi_771_ = type_20_();
                                                            phi_772_ = true;
                                                        }
                                                        let _e9823_ = phi_771_;
                                                        let _e9825_ = phi_772_;
                                                        if _e9825_ {
                                                            phi_776_ = _e9764_;
                                                        } else {
                                                            phi_776_ = _e9823_;
                                                        }
                                                        let _e9827_ = phi_776_;
                                                        workgroupBarrier();
                                                        if _e9733_ {
                                                            let _e9828_ = (_e9624_ & 127u);
                                                            if (_e9828_ < 1024u) {
                                                            } else {
                                                                phi_20454_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9828_] = _e9827_.member;
                                                            let _e9833_ = (128u + _e9828_);
                                                            if (_e9833_ < 1024u) {
                                                            } else {
                                                                phi_20454_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9833_] = _e9827_.member_1_;
                                                            let _e9837_ = (256u + _e9828_);
                                                            if (_e9837_ < 1024u) {
                                                            } else {
                                                                phi_20454_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9837_] = _e9827_.member_2_;
                                                            let _e9841_ = (384u + _e9828_);
                                                            if (_e9841_ < 1024u) {
                                                            } else {
                                                                phi_20454_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9841_] = _e9827_.member_3_;
                                                            let _e9845_ = (512u + _e9828_);
                                                            if (_e9845_ < 1024u) {
                                                            } else {
                                                                phi_20454_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9845_] = _e9827_.member_4_;
                                                            let _e9849_ = (640u + _e9828_);
                                                            if (_e9849_ < 1024u) {
                                                            } else {
                                                                phi_20454_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e9849_] = _e9827_.member_5_;
                                                            phi_829_ = _e9827_;
                                                        } else {
                                                            phi_829_ = _e9764_;
                                                        }
                                                        let _e9853_ = phi_829_;
                                                        workgroupBarrier();
                                                        phi_666_ = (_e9762_ << bitcast<u32>(1i));
                                                        phi_669_ = _e9853_;
                                                    } else {
                                                        phi_666_ = u32();
                                                        phi_669_ = type_20_();
                                                    }
                                                    let _e9857_ = phi_666_;
                                                    let _e9859_ = phi_669_;
                                                    phi_665_ = _e9857_;
                                                    phi_668_ = _e9859_;
                                                    phi_20454_ = _e9545_;
                                                    if !(_e9765_) {
                                                        break;
                                                    }
                                                }
                                                let _e9862_ = phi_20454_;
                                                phi_20484_ = _e9862_;
                                                if _e9862_ {
                                                    break;
                                                }
                                                let _e9863_ = (_e9626_ + 1u);
                                                if (_e9863_ < 128u) {
                                                    let _e9865_ = (_e9863_ & 127u);
                                                    if (_e9865_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9868_ = scan_scratch[_e9865_];
                                                    let _e9869_ = (128u + _e9865_);
                                                    if (_e9869_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9872_ = scan_scratch[_e9869_];
                                                    let _e9873_ = (256u + _e9865_);
                                                    if (_e9873_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9876_ = scan_scratch[_e9873_];
                                                    let _e9877_ = (384u + _e9865_);
                                                    if (_e9877_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9880_ = scan_scratch[_e9877_];
                                                    let _e9881_ = (512u + _e9865_);
                                                    if (_e9881_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9884_ = scan_scratch[_e9881_];
                                                    let _e9885_ = (640u + _e9865_);
                                                    if (_e9885_ < 1024u) {
                                                    } else {
                                                        phi_20484_ = true;
                                                        break;
                                                    }
                                                    let _e9888_ = scan_scratch[_e9885_];
                                                    phi_887_ = type_20_(_e9868_, _e9872_, _e9876_, _e9880_, _e9884_, _e9888_);
                                                } else {
                                                    phi_887_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e9891_ = phi_887_;
                                                if _e9628_ {
                                                    phi_938_ = _e9891_;
                                                } else {
                                                    phi_938_ = type_20_(((_e9708_.member * _e9891_.member) + (_e9708_.member_1_ * _e9891_.member_2_)), ((_e9708_.member * _e9891_.member_1_) + (_e9708_.member_1_ * _e9891_.member_3_)), ((_e9708_.member_2_ * _e9891_.member) + (_e9708_.member_3_ * _e9891_.member_2_)), ((_e9708_.member_2_ * _e9891_.member_1_) + (_e9708_.member_3_ * _e9891_.member_3_)), (((_e9708_.member * _e9891_.member_4_) + (_e9708_.member_1_ * _e9891_.member_5_)) + _e9708_.member_4_), (((_e9708_.member_2_ * _e9891_.member_4_) + (_e9708_.member_3_ * _e9891_.member_5_)) + _e9708_.member_5_));
                                                }
                                                let _e9926_ = phi_938_;
                                                let _e9928_ = scan_scratch[0];
                                                let _e9930_ = scan_scratch[128];
                                                let _e9932_ = scan_scratch[256];
                                                let _e9934_ = scan_scratch[384];
                                                let _e9936_ = scan_scratch[512];
                                                let _e9938_ = scan_scratch[640];
                                                workgroupBarrier();
                                                if _e9557_ {
                                                    let _e9964_ = ((((_e129_ * 8u) + (((_e128_ * _e122_) + _e108_) * 16u)) + (((_e9542_ * 4u) + _e9555_) * 2u)) + 1u);
                                                    let _e9965_ = (_e9964_ < _e106_);
                                                    if _e9965_ {
                                                        if _e9965_ {
                                                        } else {
                                                            phi_20484_ = true;
                                                            break;
                                                        }
                                                        let _e9968_ = tile_adj_boundaries.member[_e9964_];
                                                        phi_1030_ = _e9968_;
                                                    } else {
                                                        phi_1030_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e9970_ = phi_1030_;
                                                    let _e9973_ = bitcast<u32>((((_e9926_.member * _e9623_[0]) + (_e9926_.member_1_ * _e9623_[1])) + _e9926_.member_4_));
                                                    let _e9974_ = (_e9973_ & 2139095040u);
                                                    if (_e9974_ == 2139095040u) {
                                                        phi_1044_ = true;
                                                    } else {
                                                        phi_1044_ = (_e9974_ == 0u);
                                                    }
                                                    let _e9978_ = phi_1044_;
                                                    let _e9981_ = bitcast<u32>((((_e9926_.member_2_ * _e9623_[0]) + (_e9926_.member_3_ * _e9623_[1])) + _e9926_.member_5_));
                                                    let _e9982_ = (_e9981_ & 2139095040u);
                                                    if (_e9982_ == 2139095040u) {
                                                        phi_1060_ = true;
                                                    } else {
                                                        phi_1060_ = (_e9982_ == 0u);
                                                    }
                                                    let _e9986_ = phi_1060_;
                                                    if _e9965_ {
                                                        if _e9965_ {
                                                        } else {
                                                            phi_20484_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e9964_] = vec4<f32>(_e9970_.x, _e9970_.y, bitcast<f32>(select(_e9973_, 0u, _e9978_)), bitcast<f32>(select(_e9981_, 0u, _e9986_)));
                                                    }
                                                }
                                                if (_e108_ == 0u) {
                                                    let _e9996_ = (((_e9928_ * _e9623_[0]) + (_e9930_ * _e9623_[1])) + _e9936_);
                                                    let _e10000_ = (((_e9932_ * _e9623_[0]) + (_e9934_ * _e9623_[1])) + _e9938_);
                                                    if _e9589_ {
                                                        let _e10064_ = bitcast<u32>(_e9996_);
                                                        let _e10065_ = (_e10064_ & 2139095040u);
                                                        if (_e10065_ == 2139095040u) {
                                                            phi_1107_ = true;
                                                        } else {
                                                            phi_1107_ = (_e10065_ == 0u);
                                                        }
                                                        let _e10069_ = phi_1107_;
                                                        let _e10071_ = bitcast<f32>(select(_e10064_, 0u, _e10069_));
                                                        let _e10072_ = (_e9555_ & 3u);
                                                        switch bitcast<i32>(_e10072_) {
                                                            case 0: {
                                                                phi_1123_ = vec4<f32>(_e10071_, _e9553_.y, _e9553_.z, _e9553_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1123_ = vec4<f32>(_e9553_.x, _e10071_, _e9553_.z, _e9553_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1123_ = vec4<f32>(_e9553_.x, _e9553_.y, _e10071_, _e9553_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1123_ = vec4<f32>(_e9553_.x, _e9553_.y, _e9553_.z, _e10071_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10095_ = phi_1123_;
                                                        let _e10096_ = bitcast<u32>(_e10000_);
                                                        let _e10097_ = (_e10096_ & 2139095040u);
                                                        if (_e10097_ == 2139095040u) {
                                                            phi_1134_ = true;
                                                        } else {
                                                            phi_1134_ = (_e10097_ == 0u);
                                                        }
                                                        let _e10101_ = phi_1134_;
                                                        let _e10103_ = bitcast<f32>(select(_e10096_, 0u, _e10101_));
                                                        switch bitcast<i32>(_e10072_) {
                                                            case 0: {
                                                                phi_1150_ = vec4<f32>(_e10103_, _e9551_.y, _e9551_.z, _e9551_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1150_ = vec4<f32>(_e9551_.x, _e10103_, _e9551_.z, _e9551_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1150_ = vec4<f32>(_e9551_.x, _e9551_.y, _e10103_, _e9551_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1150_ = vec4<f32>(_e9551_.x, _e9551_.y, _e9551_.z, _e10103_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10126_ = phi_1150_;
                                                        phi_1205_ = _e9547_;
                                                        phi_1206_ = _e9549_;
                                                        phi_1207_ = _e10126_;
                                                        phi_1208_ = _e10095_;
                                                    } else {
                                                        let _e10001_ = bitcast<u32>(_e9996_);
                                                        let _e10002_ = (_e10001_ & 2139095040u);
                                                        if (_e10002_ == 2139095040u) {
                                                            phi_1161_ = true;
                                                        } else {
                                                            phi_1161_ = (_e10002_ == 0u);
                                                        }
                                                        let _e10006_ = phi_1161_;
                                                        let _e10008_ = bitcast<f32>(select(_e10001_, 0u, _e10006_));
                                                        let _e10009_ = (_e9555_ & 3u);
                                                        switch bitcast<i32>(_e10009_) {
                                                            case 0: {
                                                                phi_1177_ = vec4<f32>(_e10008_, _e9549_.y, _e9549_.z, _e9549_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1177_ = vec4<f32>(_e9549_.x, _e10008_, _e9549_.z, _e9549_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1177_ = vec4<f32>(_e9549_.x, _e9549_.y, _e10008_, _e9549_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1177_ = vec4<f32>(_e9549_.x, _e9549_.y, _e9549_.z, _e10008_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10032_ = phi_1177_;
                                                        let _e10033_ = bitcast<u32>(_e10000_);
                                                        let _e10034_ = (_e10033_ & 2139095040u);
                                                        if (_e10034_ == 2139095040u) {
                                                            phi_1188_ = true;
                                                        } else {
                                                            phi_1188_ = (_e10034_ == 0u);
                                                        }
                                                        let _e10038_ = phi_1188_;
                                                        let _e10040_ = bitcast<f32>(select(_e10033_, 0u, _e10038_));
                                                        switch bitcast<i32>(_e10009_) {
                                                            case 0: {
                                                                phi_1204_ = vec4<f32>(_e10040_, _e9547_.y, _e9547_.z, _e9547_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1204_ = vec4<f32>(_e9547_.x, _e10040_, _e9547_.z, _e9547_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1204_ = vec4<f32>(_e9547_.x, _e9547_.y, _e10040_, _e9547_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1204_ = vec4<f32>(_e9547_.x, _e9547_.y, _e9547_.z, _e10040_);
                                                                break;
                                                            }
                                                        }
                                                        let _e10063_ = phi_1204_;
                                                        phi_1205_ = _e10063_;
                                                        phi_1206_ = _e10032_;
                                                        phi_1207_ = _e9551_;
                                                        phi_1208_ = _e9553_;
                                                    }
                                                    let _e10128_ = phi_1205_;
                                                    let _e10130_ = phi_1206_;
                                                    let _e10132_ = phi_1207_;
                                                    let _e10134_ = phi_1208_;
                                                    phi_1209_ = _e10128_;
                                                    phi_1210_ = _e10130_;
                                                    phi_1211_ = _e10132_;
                                                    phi_1212_ = _e10134_;
                                                } else {
                                                    phi_1209_ = _e9547_;
                                                    phi_1210_ = _e9549_;
                                                    phi_1211_ = _e9551_;
                                                    phi_1212_ = _e9553_;
                                                }
                                                let _e10136_ = phi_1209_;
                                                let _e10138_ = phi_1210_;
                                                let _e10140_ = phi_1211_;
                                                let _e10142_ = phi_1212_;
                                                phi_20485_ = _e9862_;
                                                phi_298_ = _e10136_;
                                                phi_301_ = _e10138_;
                                                phi_303_ = _e10140_;
                                                phi_305_ = _e10142_;
                                                phi_307_ = (_e9555_ + 1u);
                                            } else {
                                                phi_20485_ = _e9545_;
                                                phi_298_ = vec4<f32>();
                                                phi_301_ = vec4<f32>();
                                                phi_303_ = vec4<f32>();
                                                phi_305_ = vec4<f32>();
                                                phi_307_ = u32();
                                            }
                                            let _e10145_ = phi_20485_;
                                            let _e10147_ = phi_298_;
                                            let _e10149_ = phi_301_;
                                            let _e10151_ = phi_303_;
                                            let _e10153_ = phi_305_;
                                            let _e10155_ = phi_307_;
                                            phi_20471_ = _e10145_;
                                            phi_297_ = _e10147_;
                                            phi_300_ = _e10149_;
                                            phi_302_ = _e10151_;
                                            phi_304_ = _e10153_;
                                            phi_306_ = _e10155_;
                                            phi_20484_ = _e10145_;
                                            if !(_e9556_) {
                                                break;
                                            }
                                        }
                                        let _e10158_ = phi_20484_;
                                        phi_20509_ = _e10158_;
                                        if _e10158_ {
                                            break;
                                        }
                                        phi_20510_ = _e10158_;
                                        let _e11393_ = local_111_;
                                        phi_280_ = _e11393_;
                                        let _e11396_ = local_112_;
                                        phi_283_ = _e11396_;
                                        let _e11399_ = local_113_;
                                        phi_285_ = _e11399_;
                                        let _e11402_ = local_114_;
                                        phi_287_ = _e11402_;
                                        phi_289_ = (_e9542_ + 1u);
                                    } else {
                                        phi_20510_ = _e9532_;
                                        phi_280_ = vec4<f32>();
                                        phi_283_ = vec4<f32>();
                                        phi_285_ = vec4<f32>();
                                        phi_287_ = vec4<f32>();
                                        phi_289_ = u32();
                                    }
                                    let _e10161_ = phi_20510_;
                                    let _e10163_ = phi_280_;
                                    let _e10165_ = phi_283_;
                                    let _e10167_ = phi_285_;
                                    let _e10169_ = phi_287_;
                                    let _e10171_ = phi_289_;
                                    phi_20472_ = _e10161_;
                                    phi_279_ = _e10163_;
                                    phi_282_ = _e10165_;
                                    phi_284_ = _e10167_;
                                    phi_286_ = _e10169_;
                                    phi_288_ = _e10171_;
                                    phi_20509_ = _e10161_;
                                    if !(_e9543_) {
                                        break;
                                    }
                                }
                                let _e10174_ = phi_20509_;
                                if _e10174_ {
                                    break;
                                }
                                if (_e108_ == 0u) {
                                    if _e9503_ {
                                        if _e9503_ {
                                        } else {
                                            break;
                                        }
                                        let _e10179_ = local_107_;
                                        tile_adj_boundaries.member[_e9502_] = _e10179_;
                                    }
                                    if _e9510_ {
                                        if _e9510_ {
                                        } else {
                                            break;
                                        }
                                        let _e10183_ = local_108_;
                                        tile_adj_boundaries.member[_e9509_] = _e10183_;
                                    }
                                    if _e134_ {
                                    } else {
                                        if _e9517_ {
                                            if _e9517_ {
                                            } else {
                                                break;
                                            }
                                            let _e10187_ = local_109_;
                                            tile_adj_boundaries.member[_e9516_] = _e10187_;
                                        }
                                        if _e9524_ {
                                            if _e9524_ {
                                            } else {
                                                break;
                                            }
                                            let _e10191_ = local_110_;
                                            tile_adj_boundaries.member[_e9523_] = _e10191_;
                                        }
                                    }
                                }
                            } else {
                                let _e141_ = uniforms.member.member_4_;
                                let _e143_ = (_e141_ + _e88_.x);
                                if (_e143_ >= _e122_) {
                                } else {
                                    let _e145_ = (_e128_ * 20u);
                                    let _e146_ = (_e145_ < _e96_);
                                    if _e146_ {
                                        if _e146_ {
                                        } else {
                                            break;
                                        }
                                        let _e149_ = stage_params.member[_e145_];
                                        phi_1287_ = _e149_;
                                    } else {
                                        phi_1287_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e151_ = phi_1287_;
                                    let _e152_ = (_e145_ + 1u);
                                    let _e153_ = (_e152_ < _e96_);
                                    if _e153_ {
                                        if _e153_ {
                                        } else {
                                            break;
                                        }
                                        let _e156_ = stage_params.member[_e152_];
                                        phi_1300_ = _e156_;
                                    } else {
                                        phi_1300_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e158_ = phi_1300_;
                                    let _e159_ = (_e145_ + 2u);
                                    let _e160_ = (_e159_ < _e96_);
                                    if _e160_ {
                                        if _e160_ {
                                        } else {
                                            break;
                                        }
                                        let _e163_ = stage_params.member[_e159_];
                                        phi_1313_ = _e163_;
                                    } else {
                                        phi_1313_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e165_ = phi_1313_;
                                    let _e166_ = (_e145_ + 3u);
                                    let _e167_ = (_e166_ < _e96_);
                                    if _e167_ {
                                        if _e167_ {
                                        } else {
                                            break;
                                        }
                                        let _e170_ = stage_params.member[_e166_];
                                        phi_1326_ = _e170_;
                                    } else {
                                        phi_1326_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e172_ = phi_1326_;
                                    let _e173_ = (_e145_ + 4u);
                                    let _e174_ = (_e173_ < _e96_);
                                    if _e174_ {
                                        if _e174_ {
                                        } else {
                                            break;
                                        }
                                        let _e177_ = stage_params.member[_e173_];
                                        phi_1339_ = _e177_;
                                    } else {
                                        phi_1339_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e179_ = phi_1339_;
                                    let _e180_ = (_e145_ + 5u);
                                    let _e181_ = (_e180_ < _e96_);
                                    if _e181_ {
                                        if _e181_ {
                                        } else {
                                            break;
                                        }
                                        let _e184_ = stage_params.member[_e180_];
                                        phi_1352_ = _e184_;
                                    } else {
                                        phi_1352_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e186_ = phi_1352_;
                                    let _e187_ = (_e145_ + 6u);
                                    let _e188_ = (_e187_ < _e96_);
                                    if _e188_ {
                                        if _e188_ {
                                        } else {
                                            break;
                                        }
                                        let _e191_ = stage_params.member[_e187_];
                                        phi_1365_ = _e191_;
                                    } else {
                                        phi_1365_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e193_ = phi_1365_;
                                    let _e194_ = (_e145_ + 7u);
                                    let _e195_ = (_e194_ < _e96_);
                                    if _e195_ {
                                        if _e195_ {
                                        } else {
                                            break;
                                        }
                                        let _e198_ = stage_params.member[_e194_];
                                        phi_1378_ = _e198_;
                                    } else {
                                        phi_1378_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e200_ = phi_1378_;
                                    let _e201_ = (_e145_ + 8u);
                                    let _e202_ = (_e201_ < _e96_);
                                    if _e202_ {
                                        if _e202_ {
                                        } else {
                                            break;
                                        }
                                        let _e205_ = stage_params.member[_e201_];
                                        phi_1391_ = _e205_;
                                    } else {
                                        phi_1391_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e207_ = phi_1391_;
                                    let _e208_ = (_e145_ + 9u);
                                    let _e209_ = (_e208_ < _e96_);
                                    if _e209_ {
                                        if _e209_ {
                                        } else {
                                            break;
                                        }
                                        let _e212_ = stage_params.member[_e208_];
                                        phi_1404_ = _e212_;
                                    } else {
                                        phi_1404_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e214_ = phi_1404_;
                                    let _e215_ = (_e145_ + 10u);
                                    let _e216_ = (_e215_ < _e96_);
                                    if _e216_ {
                                        if _e216_ {
                                        } else {
                                            break;
                                        }
                                        let _e219_ = stage_params.member[_e215_];
                                        phi_1417_ = _e219_;
                                    } else {
                                        phi_1417_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e221_ = phi_1417_;
                                    let _e222_ = (_e145_ + 11u);
                                    let _e223_ = (_e222_ < _e96_);
                                    if _e223_ {
                                        if _e223_ {
                                        } else {
                                            break;
                                        }
                                        let _e226_ = stage_params.member[_e222_];
                                        phi_1430_ = _e226_;
                                    } else {
                                        phi_1430_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e228_ = phi_1430_;
                                    let _e229_ = (_e145_ + 12u);
                                    let _e230_ = (_e229_ < _e96_);
                                    if _e230_ {
                                        if _e230_ {
                                        } else {
                                            break;
                                        }
                                        let _e233_ = stage_params.member[_e229_];
                                        phi_1443_ = _e233_;
                                    } else {
                                        phi_1443_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e235_ = phi_1443_;
                                    let _e237_ = (_e145_ + 13u);
                                    let _e238_ = (_e237_ < _e96_);
                                    if _e238_ {
                                        if _e238_ {
                                        } else {
                                            break;
                                        }
                                        let _e241_ = stage_params.member[_e237_];
                                        phi_1457_ = _e241_;
                                    } else {
                                        phi_1457_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e243_ = phi_1457_;
                                    let _e244_ = (_e145_ + 14u);
                                    let _e245_ = (_e244_ < _e96_);
                                    if _e245_ {
                                        if _e245_ {
                                        } else {
                                            break;
                                        }
                                        let _e248_ = stage_params.member[_e244_];
                                        phi_1470_ = _e248_;
                                    } else {
                                        phi_1470_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e250_ = phi_1470_;
                                    let _e251_ = (_e145_ + 15u);
                                    let _e252_ = (_e251_ < _e96_);
                                    if _e252_ {
                                        if _e252_ {
                                        } else {
                                            break;
                                        }
                                        let _e255_ = stage_params.member[_e251_];
                                        phi_1483_ = _e255_;
                                    } else {
                                        phi_1483_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e257_ = phi_1483_;
                                    let _e258_ = (_e145_ + 16u);
                                    let _e259_ = (_e258_ < _e96_);
                                    if _e259_ {
                                        if _e259_ {
                                        } else {
                                            break;
                                        }
                                        let _e262_ = stage_params.member[_e258_];
                                        phi_1496_ = _e262_;
                                    } else {
                                        phi_1496_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e264_ = phi_1496_;
                                    let _e265_ = (_e145_ + 17u);
                                    let _e266_ = (_e265_ < _e96_);
                                    if _e266_ {
                                        if _e266_ {
                                        } else {
                                            break;
                                        }
                                        let _e269_ = stage_params.member[_e265_];
                                        phi_1509_ = _e269_;
                                    } else {
                                        phi_1509_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e271_ = phi_1509_;
                                    let _e272_ = (_e145_ + 18u);
                                    let _e273_ = (_e272_ < _e96_);
                                    if _e273_ {
                                        if _e273_ {
                                        } else {
                                            break;
                                        }
                                        let _e276_ = stage_params.member[_e272_];
                                        phi_1522_ = _e276_;
                                    } else {
                                        phi_1522_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e278_ = phi_1522_;
                                    let _e282_ = ((_e132_ & 4u) != 0u);
                                    let _e285_ = uniforms.member.member_6_;
                                    let _e286_ = select(2u, 1u, _e134_);
                                    let _e287_ = select(4u, 2u, _e134_);
                                    let _e289_ = (_e143_ * 256u);
                                    let _e290_ = (_e289_ + _e108_);
                                    let _e291_ = (_e290_ < _e119_);
                                    if (_e289_ >= _e119_) {
                                        phi_1572_ = 0u;
                                    } else {
                                        let _e293_ = (_e119_ - _e289_);
                                        phi_1572_ = select(_e293_, 256u, (_e293_ > 256u));
                                    }
                                    let _e297_ = phi_1572_;
                                    let _e299_ = ((_e128_ * _e119_) + _e290_);
                                    let _e300_ = (_e129_ * _e119_);
                                    if _e291_ {
                                        if (_e285_ == 0u) {
                                            let _e394_ = (((_e88_.z * _e119_) + _e290_) * _e286_);
                                            let _e395_ = (_e394_ < _e92_);
                                            if _e395_ {
                                                if _e395_ {
                                                } else {
                                                    break;
                                                }
                                                let _e398_ = inputs.member[_e394_];
                                                phi_1597_ = _e398_;
                                            } else {
                                                phi_1597_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e400_ = phi_1597_;
                                            if _e134_ {
                                                phi_1614_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e401_ = (_e394_ + 1u);
                                                let _e402_ = (_e401_ < _e92_);
                                                if _e402_ {
                                                    if _e402_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e405_ = inputs.member[_e401_];
                                                    phi_1613_ = _e405_;
                                                } else {
                                                    phi_1613_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e407_ = phi_1613_;
                                                phi_1614_ = _e407_;
                                            }
                                            let _e409_ = phi_1614_;
                                            if _e134_ {
                                                let _e616_ = bitcast<u32>(_e400_.x);
                                                let _e617_ = (_e616_ & 2139095040u);
                                                if (_e617_ == 2139095040u) {
                                                    phi_1629_ = true;
                                                } else {
                                                    phi_1629_ = (_e617_ == 0u);
                                                }
                                                let _e621_ = phi_1629_;
                                                let _e623_ = bitcast<f32>(select(_e616_, 0u, _e621_));
                                                let _e625_ = bitcast<u32>(_e400_.y);
                                                let _e626_ = (_e625_ & 2139095040u);
                                                if (_e626_ == 2139095040u) {
                                                    phi_1646_ = true;
                                                } else {
                                                    phi_1646_ = (_e626_ == 0u);
                                                }
                                                let _e630_ = phi_1646_;
                                                let _e632_ = bitcast<f32>(select(_e625_, 0u, _e630_));
                                                let _e634_ = bitcast<u32>(_e400_.z);
                                                let _e635_ = (_e634_ & 2139095040u);
                                                if (_e635_ == 2139095040u) {
                                                    phi_1663_ = true;
                                                } else {
                                                    phi_1663_ = (_e635_ == 0u);
                                                }
                                                let _e639_ = phi_1663_;
                                                let _e641_ = bitcast<f32>(select(_e634_, 0u, _e639_));
                                                let _e674_ = bitcast<u32>((((_e243_.x * _e623_) + (_e257_.x * _e632_)) + (_e271_.x * _e641_)));
                                                let _e675_ = (_e674_ & 2139095040u);
                                                if (_e675_ == 2139095040u) {
                                                    phi_1711_ = true;
                                                } else {
                                                    phi_1711_ = (_e675_ == 0u);
                                                }
                                                let _e679_ = phi_1711_;
                                                let _e682_ = bitcast<u32>((((_e243_.y * _e623_) + (_e257_.y * _e632_)) + (_e271_.y * _e641_)));
                                                let _e683_ = (_e682_ & 2139095040u);
                                                if (_e683_ == 2139095040u) {
                                                    phi_1727_ = true;
                                                } else {
                                                    phi_1727_ = (_e683_ == 0u);
                                                }
                                                let _e687_ = phi_1727_;
                                                let _e690_ = bitcast<u32>((((_e243_.z * _e623_) + (_e257_.z * _e632_)) + (_e271_.z * _e641_)));
                                                let _e691_ = (_e690_ & 2139095040u);
                                                if (_e691_ == 2139095040u) {
                                                    phi_1743_ = true;
                                                } else {
                                                    phi_1743_ = (_e691_ == 0u);
                                                }
                                                let _e695_ = phi_1743_;
                                                let _e698_ = bitcast<u32>((((_e243_.w * _e623_) + (_e257_.w * _e632_)) + (_e271_.w * _e641_)));
                                                let _e699_ = (_e698_ & 2139095040u);
                                                if (_e699_ == 2139095040u) {
                                                    phi_1759_ = true;
                                                } else {
                                                    phi_1759_ = (_e699_ == 0u);
                                                }
                                                let _e703_ = phi_1759_;
                                                let _e706_ = vec4<f32>(bitcast<f32>(select(_e674_, 0u, _e679_)), bitcast<f32>(select(_e682_, 0u, _e687_)), bitcast<f32>(select(_e690_, 0u, _e695_)), bitcast<f32>(select(_e698_, 0u, _e703_)));
                                                phi_2084_ = type_21_(_e706_, _e706_);
                                            } else {
                                                let _e411_ = bitcast<u32>(_e400_.x);
                                                let _e412_ = (_e411_ & 2139095040u);
                                                if (_e412_ == 2139095040u) {
                                                    phi_1778_ = true;
                                                } else {
                                                    phi_1778_ = (_e412_ == 0u);
                                                }
                                                let _e416_ = phi_1778_;
                                                let _e418_ = bitcast<f32>(select(_e411_, 0u, _e416_));
                                                let _e420_ = bitcast<u32>(_e400_.y);
                                                let _e421_ = (_e420_ & 2139095040u);
                                                if (_e421_ == 2139095040u) {
                                                    phi_1795_ = true;
                                                } else {
                                                    phi_1795_ = (_e421_ == 0u);
                                                }
                                                let _e425_ = phi_1795_;
                                                let _e427_ = bitcast<f32>(select(_e420_, 0u, _e425_));
                                                let _e429_ = bitcast<u32>(_e400_.z);
                                                let _e430_ = (_e429_ & 2139095040u);
                                                if (_e430_ == 2139095040u) {
                                                    phi_1812_ = true;
                                                } else {
                                                    phi_1812_ = (_e430_ == 0u);
                                                }
                                                let _e434_ = phi_1812_;
                                                let _e436_ = bitcast<f32>(select(_e429_, 0u, _e434_));
                                                let _e438_ = bitcast<u32>(_e400_.w);
                                                let _e439_ = (_e438_ & 2139095040u);
                                                if (_e439_ == 2139095040u) {
                                                    phi_1829_ = true;
                                                } else {
                                                    phi_1829_ = (_e439_ == 0u);
                                                }
                                                let _e443_ = phi_1829_;
                                                let _e445_ = bitcast<f32>(select(_e438_, 0u, _e443_));
                                                let _e447_ = bitcast<u32>(_e409_.x);
                                                let _e448_ = (_e447_ & 2139095040u);
                                                if (_e448_ == 2139095040u) {
                                                    phi_1846_ = true;
                                                } else {
                                                    phi_1846_ = (_e448_ == 0u);
                                                }
                                                let _e452_ = phi_1846_;
                                                let _e454_ = bitcast<f32>(select(_e447_, 0u, _e452_));
                                                let _e456_ = bitcast<u32>(_e409_.y);
                                                let _e457_ = (_e456_ & 2139095040u);
                                                if (_e457_ == 2139095040u) {
                                                    phi_1863_ = true;
                                                } else {
                                                    phi_1863_ = (_e457_ == 0u);
                                                }
                                                let _e461_ = phi_1863_;
                                                let _e463_ = bitcast<f32>(select(_e456_, 0u, _e461_));
                                                let _e465_ = (0.5f * (_e418_ + _e427_));
                                                let _e467_ = (0.5f * (_e418_ - _e427_));
                                                let _e469_ = (0.5f * (_e436_ + _e445_));
                                                let _e471_ = (0.5f * (_e436_ - _e445_));
                                                let _e473_ = (0.5f * (_e454_ + _e463_));
                                                let _e475_ = (0.5f * (_e454_ - _e463_));
                                                let _e504_ = (((_e243_.x * _e465_) + (_e257_.x * _e469_)) + (_e271_.x * _e473_));
                                                let _e505_ = (((_e243_.y * _e465_) + (_e257_.y * _e469_)) + (_e271_.y * _e473_));
                                                let _e506_ = (((_e243_.z * _e465_) + (_e257_.z * _e469_)) + (_e271_.z * _e473_));
                                                let _e507_ = (((_e243_.w * _e465_) + (_e257_.w * _e469_)) + (_e271_.w * _e473_));
                                                let _e536_ = (((_e250_.x * _e467_) + (_e264_.x * _e471_)) + (_e278_.x * _e475_));
                                                let _e537_ = (((_e250_.y * _e467_) + (_e264_.y * _e471_)) + (_e278_.y * _e475_));
                                                let _e538_ = (((_e250_.z * _e467_) + (_e264_.z * _e471_)) + (_e278_.z * _e475_));
                                                let _e539_ = (((_e250_.w * _e467_) + (_e264_.w * _e471_)) + (_e278_.w * _e475_));
                                                let _e544_ = bitcast<u32>((_e504_ + _e536_));
                                                let _e545_ = (_e544_ & 2139095040u);
                                                if (_e545_ == 2139095040u) {
                                                    phi_1959_ = true;
                                                } else {
                                                    phi_1959_ = (_e545_ == 0u);
                                                }
                                                let _e549_ = phi_1959_;
                                                let _e552_ = bitcast<u32>((_e505_ + _e537_));
                                                let _e553_ = (_e552_ & 2139095040u);
                                                if (_e553_ == 2139095040u) {
                                                    phi_1975_ = true;
                                                } else {
                                                    phi_1975_ = (_e553_ == 0u);
                                                }
                                                let _e557_ = phi_1975_;
                                                let _e560_ = bitcast<u32>((_e506_ + _e538_));
                                                let _e561_ = (_e560_ & 2139095040u);
                                                if (_e561_ == 2139095040u) {
                                                    phi_1991_ = true;
                                                } else {
                                                    phi_1991_ = (_e561_ == 0u);
                                                }
                                                let _e565_ = phi_1991_;
                                                let _e568_ = bitcast<u32>((_e507_ + _e539_));
                                                let _e569_ = (_e568_ & 2139095040u);
                                                if (_e569_ == 2139095040u) {
                                                    phi_2007_ = true;
                                                } else {
                                                    phi_2007_ = (_e569_ == 0u);
                                                }
                                                let _e573_ = phi_2007_;
                                                let _e581_ = bitcast<u32>((_e504_ - _e536_));
                                                let _e582_ = (_e581_ & 2139095040u);
                                                if (_e582_ == 2139095040u) {
                                                    phi_2028_ = true;
                                                } else {
                                                    phi_2028_ = (_e582_ == 0u);
                                                }
                                                let _e586_ = phi_2028_;
                                                let _e589_ = bitcast<u32>((_e505_ - _e537_));
                                                let _e590_ = (_e589_ & 2139095040u);
                                                if (_e590_ == 2139095040u) {
                                                    phi_2044_ = true;
                                                } else {
                                                    phi_2044_ = (_e590_ == 0u);
                                                }
                                                let _e594_ = phi_2044_;
                                                let _e597_ = bitcast<u32>((_e506_ - _e538_));
                                                let _e598_ = (_e597_ & 2139095040u);
                                                if (_e598_ == 2139095040u) {
                                                    phi_2060_ = true;
                                                } else {
                                                    phi_2060_ = (_e598_ == 0u);
                                                }
                                                let _e602_ = phi_2060_;
                                                let _e605_ = bitcast<u32>((_e507_ - _e539_));
                                                let _e606_ = (_e605_ & 2139095040u);
                                                if (_e606_ == 2139095040u) {
                                                    phi_2076_ = true;
                                                } else {
                                                    phi_2076_ = (_e606_ == 0u);
                                                }
                                                let _e610_ = phi_2076_;
                                                phi_2084_ = type_21_(vec4<f32>(bitcast<f32>(select(_e544_, 0u, _e549_)), bitcast<f32>(select(_e552_, 0u, _e557_)), bitcast<f32>(select(_e560_, 0u, _e565_)), bitcast<f32>(select(_e568_, 0u, _e573_))), vec4<f32>(bitcast<f32>(select(_e581_, 0u, _e586_)), bitcast<f32>(select(_e589_, 0u, _e594_)), bitcast<f32>(select(_e597_, 0u, _e602_)), bitcast<f32>(select(_e605_, 0u, _e610_))));
                                            }
                                            let _e709_ = phi_2084_;
                                            phi_2255_ = _e709_.member_1_;
                                            phi_2256_ = _e709_.member;
                                            phi_2257_ = _e409_;
                                            phi_2258_ = _e400_;
                                        } else {
                                            let _e302_ = (_e299_ * _e286_);
                                            let _e303_ = (_e302_ < _e92_);
                                            if _e303_ {
                                                if _e303_ {
                                                } else {
                                                    break;
                                                }
                                                let _e306_ = inputs.member[_e302_];
                                                phi_2099_ = _e306_;
                                            } else {
                                                phi_2099_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e308_ = phi_2099_;
                                            let _e310_ = bitcast<u32>(_e308_.x);
                                            let _e311_ = (_e310_ & 2139095040u);
                                            if (_e311_ == 2139095040u) {
                                                phi_2111_ = true;
                                            } else {
                                                phi_2111_ = (_e311_ == 0u);
                                            }
                                            let _e315_ = phi_2111_;
                                            let _e319_ = bitcast<u32>(_e308_.y);
                                            let _e320_ = (_e319_ & 2139095040u);
                                            if (_e320_ == 2139095040u) {
                                                phi_2128_ = true;
                                            } else {
                                                phi_2128_ = (_e320_ == 0u);
                                            }
                                            let _e324_ = phi_2128_;
                                            let _e328_ = bitcast<u32>(_e308_.z);
                                            let _e329_ = (_e328_ & 2139095040u);
                                            if (_e329_ == 2139095040u) {
                                                phi_2145_ = true;
                                            } else {
                                                phi_2145_ = (_e329_ == 0u);
                                            }
                                            let _e333_ = phi_2145_;
                                            let _e337_ = bitcast<u32>(_e308_.w);
                                            let _e338_ = (_e337_ & 2139095040u);
                                            if (_e338_ == 2139095040u) {
                                                phi_2162_ = true;
                                            } else {
                                                phi_2162_ = (_e338_ == 0u);
                                            }
                                            let _e342_ = phi_2162_;
                                            if _e134_ {
                                                phi_2254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e346_ = (_e302_ + 1u);
                                                let _e347_ = (_e346_ < _e92_);
                                                if _e347_ {
                                                    if _e347_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e350_ = inputs.member[_e346_];
                                                    phi_2184_ = _e350_;
                                                } else {
                                                    phi_2184_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e352_ = phi_2184_;
                                                let _e354_ = bitcast<u32>(_e352_.x);
                                                let _e355_ = (_e354_ & 2139095040u);
                                                if (_e355_ == 2139095040u) {
                                                    phi_2196_ = true;
                                                } else {
                                                    phi_2196_ = (_e355_ == 0u);
                                                }
                                                let _e359_ = phi_2196_;
                                                let _e363_ = bitcast<u32>(_e352_.y);
                                                let _e364_ = (_e363_ & 2139095040u);
                                                if (_e364_ == 2139095040u) {
                                                    phi_2213_ = true;
                                                } else {
                                                    phi_2213_ = (_e364_ == 0u);
                                                }
                                                let _e368_ = phi_2213_;
                                                let _e372_ = bitcast<u32>(_e352_.z);
                                                let _e373_ = (_e372_ & 2139095040u);
                                                if (_e373_ == 2139095040u) {
                                                    phi_2230_ = true;
                                                } else {
                                                    phi_2230_ = (_e373_ == 0u);
                                                }
                                                let _e377_ = phi_2230_;
                                                let _e381_ = bitcast<u32>(_e352_.w);
                                                let _e382_ = (_e381_ & 2139095040u);
                                                if (_e382_ == 2139095040u) {
                                                    phi_2247_ = true;
                                                } else {
                                                    phi_2247_ = (_e382_ == 0u);
                                                }
                                                let _e386_ = phi_2247_;
                                                phi_2254_ = vec4<f32>(bitcast<f32>(select(_e354_, 0u, _e359_)), bitcast<f32>(select(_e363_, 0u, _e368_)), bitcast<f32>(select(_e372_, 0u, _e377_)), bitcast<f32>(select(_e381_, 0u, _e386_)));
                                            }
                                            let _e391_ = phi_2254_;
                                            phi_2255_ = _e391_;
                                            phi_2256_ = vec4<f32>(bitcast<f32>(select(_e310_, 0u, _e315_)), bitcast<f32>(select(_e319_, 0u, _e324_)), bitcast<f32>(select(_e328_, 0u, _e333_)), bitcast<f32>(select(_e337_, 0u, _e342_)));
                                            phi_2257_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2258_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e713_ = phi_2255_;
                                        let _e715_ = phi_2256_;
                                        let _e717_ = phi_2257_;
                                        let _e719_ = phi_2258_;
                                        phi_2259_ = _e713_;
                                        phi_2260_ = _e715_;
                                        phi_2261_ = _e717_;
                                        phi_2262_ = _e719_;
                                    } else {
                                        phi_2259_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2260_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2261_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_2262_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e721_ = phi_2259_;
                                    let _e723_ = phi_2260_;
                                    let _e725_ = phi_2261_;
                                    let _e727_ = phi_2262_;
                                    if _e291_ {
                                        if _e282_ {
                                            let _e728_ = (_e299_ * _e287_);
                                            if _e134_ {
                                                let _e756_ = (_e728_ < _e94_);
                                                if _e756_ {
                                                    if _e756_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e759_ = mod_inputs.member[_e728_];
                                                    phi_2284_ = _e759_;
                                                } else {
                                                    phi_2284_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e761_ = phi_2284_;
                                                let _e762_ = (_e728_ + 1u);
                                                let _e763_ = (_e762_ < _e94_);
                                                if _e763_ {
                                                    if _e763_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e766_ = mod_inputs.member[_e762_];
                                                    phi_2297_ = _e766_;
                                                } else {
                                                    phi_2297_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e768_ = phi_2297_;
                                                phi_2349_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2350_ = _e768_;
                                                phi_2351_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_2352_ = _e761_;
                                            } else {
                                                let _e729_ = (_e728_ < _e94_);
                                                if _e729_ {
                                                    if _e729_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e732_ = mod_inputs.member[_e728_];
                                                    phi_2309_ = _e732_;
                                                } else {
                                                    phi_2309_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e734_ = phi_2309_;
                                                let _e735_ = (_e728_ + 1u);
                                                let _e736_ = (_e735_ < _e94_);
                                                if _e736_ {
                                                    if _e736_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e739_ = mod_inputs.member[_e735_];
                                                    phi_2322_ = _e739_;
                                                } else {
                                                    phi_2322_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e741_ = phi_2322_;
                                                let _e742_ = (_e728_ + 2u);
                                                let _e743_ = (_e742_ < _e94_);
                                                if _e743_ {
                                                    if _e743_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e746_ = mod_inputs.member[_e742_];
                                                    phi_2335_ = _e746_;
                                                } else {
                                                    phi_2335_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e748_ = phi_2335_;
                                                let _e749_ = (_e728_ + 3u);
                                                let _e750_ = (_e749_ < _e94_);
                                                if _e750_ {
                                                    if _e750_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e753_ = mod_inputs.member[_e749_];
                                                    phi_2348_ = _e753_;
                                                } else {
                                                    phi_2348_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e755_ = phi_2348_;
                                                phi_2349_ = _e755_;
                                                phi_2350_ = _e748_;
                                                phi_2351_ = _e741_;
                                                phi_2352_ = _e734_;
                                            }
                                            let _e770_ = phi_2349_;
                                            let _e772_ = phi_2350_;
                                            let _e774_ = phi_2351_;
                                            let _e776_ = phi_2352_;
                                            phi_2353_ = _e770_;
                                            phi_2354_ = _e772_;
                                            phi_2355_ = _e774_;
                                            phi_2356_ = _e776_;
                                        } else {
                                            phi_2353_ = vec4<f32>();
                                            phi_2354_ = vec4<f32>();
                                            phi_2355_ = vec4<f32>();
                                            phi_2356_ = vec4<f32>();
                                        }
                                        let _e778_ = phi_2353_;
                                        let _e780_ = phi_2354_;
                                        let _e782_ = phi_2355_;
                                        let _e784_ = phi_2356_;
                                        phi_2358_ = _e778_;
                                        phi_2359_ = _e780_;
                                        phi_2360_ = _e782_;
                                        phi_2361_ = _e784_;
                                        phi_2362_ = select(true, false, _e282_);
                                    } else {
                                        phi_2358_ = vec4<f32>();
                                        phi_2359_ = vec4<f32>();
                                        phi_2360_ = vec4<f32>();
                                        phi_2361_ = vec4<f32>();
                                        phi_2362_ = true;
                                    }
                                    let _e787_ = phi_2358_;
                                    let _e789_ = phi_2359_;
                                    let _e791_ = phi_2360_;
                                    let _e793_ = phi_2361_;
                                    let _e795_ = phi_2362_;
                                    let _e796_ = vec4(_e795_);
                                    let _e797_ = select(_e787_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e798_ = select(_e789_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e799_ = select(_e791_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e800_ = select(_e793_, vec4<f32>(0f, 0f, 0f, 0f), _e796_);
                                    let _e804_ = (((_e128_ * (_e122_ + 1u)) + _e143_) * 4u);
                                    let _e805_ = (_e804_ < _e98_);
                                    if _e805_ {
                                        if _e805_ {
                                        } else {
                                            break;
                                        }
                                        let _e808_ = tile_checkpoints.member[_e804_];
                                        phi_2385_ = _e808_;
                                    } else {
                                        phi_2385_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e810_ = phi_2385_;
                                    let _e811_ = (_e804_ + 1u);
                                    let _e812_ = (_e811_ < _e98_);
                                    if _e812_ {
                                        if _e812_ {
                                        } else {
                                            break;
                                        }
                                        let _e815_ = tile_checkpoints.member[_e811_];
                                        phi_2398_ = _e815_;
                                    } else {
                                        phi_2398_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e817_ = phi_2398_;
                                    let _e818_ = (_e804_ + 2u);
                                    let _e819_ = (_e818_ < _e98_);
                                    if _e819_ {
                                        if _e819_ {
                                        } else {
                                            break;
                                        }
                                        let _e822_ = tile_checkpoints.member[_e818_];
                                        phi_2411_ = _e822_;
                                    } else {
                                        phi_2411_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e824_ = phi_2411_;
                                    let _e825_ = (_e804_ + 3u);
                                    let _e826_ = (_e825_ < _e98_);
                                    if _e826_ {
                                        if _e826_ {
                                        } else {
                                            break;
                                        }
                                        let _e829_ = tile_checkpoints.member[_e825_];
                                        phi_2424_ = _e829_;
                                    } else {
                                        phi_2424_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e831_ = phi_2424_;
                                    phi_19053_ = false;
                                    phi_2426_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2429_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2431_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2433_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2435_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2437_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2439_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2441_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_2443_ = 0u;
                                    loop {
                                        let _e833_ = phi_19053_;
                                        let _e835_ = phi_2426_;
                                        let _e837_ = phi_2429_;
                                        let _e839_ = phi_2431_;
                                        let _e841_ = phi_2433_;
                                        let _e843_ = phi_2435_;
                                        let _e845_ = phi_2437_;
                                        let _e847_ = phi_2439_;
                                        let _e849_ = phi_2441_;
                                        let _e851_ = phi_2443_;
                                        local = _e841_;
                                        local_1_ = _e841_;
                                        local_2_ = _e841_;
                                        local_3_ = _e841_;
                                        local_4_ = _e839_;
                                        local_5_ = _e839_;
                                        local_6_ = _e839_;
                                        local_7_ = _e839_;
                                        local_8_ = _e837_;
                                        local_9_ = _e837_;
                                        local_10_ = _e837_;
                                        local_11_ = _e837_;
                                        local_12_ = _e835_;
                                        local_13_ = _e835_;
                                        local_14_ = _e835_;
                                        local_15_ = _e835_;
                                        local_16_ = _e837_;
                                        local_17_ = _e837_;
                                        local_18_ = _e837_;
                                        local_19_ = _e837_;
                                        local_20_ = _e835_;
                                        local_21_ = _e835_;
                                        local_22_ = _e835_;
                                        local_23_ = _e835_;
                                        local_24_ = _e849_;
                                        local_25_ = _e849_;
                                        local_26_ = _e849_;
                                        local_27_ = _e849_;
                                        local_28_ = _e847_;
                                        local_29_ = _e847_;
                                        local_30_ = _e847_;
                                        local_31_ = _e847_;
                                        local_32_ = _e845_;
                                        local_33_ = _e845_;
                                        local_34_ = _e845_;
                                        local_35_ = _e845_;
                                        local_36_ = _e843_;
                                        local_37_ = _e843_;
                                        local_38_ = _e843_;
                                        local_39_ = _e843_;
                                        let _e852_ = (_e851_ < 4u);
                                        if _e852_ {
                                            let _e853_ = (_e851_ & 3u);
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_2461_ = _e151_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2461_ = _e151_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2461_ = _e151_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2461_ = _e151_.w;
                                                    break;
                                                }
                                            }
                                            let _e860_ = phi_2461_;
                                            let _e861_ = bitcast<u32>(_e860_);
                                            let _e862_ = (_e861_ & 2139095040u);
                                            let _e863_ = (_e862_ == 2139095040u);
                                            if _e863_ {
                                                if ((_e861_ & 2147483647u) > 2139095040u) {
                                                    phi_2527_ = 0.00001f;
                                                } else {
                                                    if ((_e861_ & 2147483648u) == 0u) {
                                                        phi_2526_ = 64f;
                                                    } else {
                                                        phi_2526_ = 0.00001f;
                                                    }
                                                    let _e880_ = phi_2526_;
                                                    phi_2527_ = _e880_;
                                                }
                                                let _e882_ = phi_2527_;
                                                phi_2586_ = _e882_;
                                            } else {
                                                if (_e860_ < 0.00001f) {
                                                    phi_2585_ = 0.00001f;
                                                } else {
                                                    if (_e860_ > 64f) {
                                                        phi_2584_ = 64f;
                                                    } else {
                                                        if _e863_ {
                                                            phi_2578_ = true;
                                                        } else {
                                                            phi_2578_ = (_e862_ == 0u);
                                                        }
                                                        let _e868_ = phi_2578_;
                                                        phi_2584_ = bitcast<f32>(select(_e861_, 0u, _e868_));
                                                    }
                                                    let _e872_ = phi_2584_;
                                                    phi_2585_ = _e872_;
                                                }
                                                let _e874_ = phi_2585_;
                                                phi_2586_ = _e874_;
                                            }
                                            let _e884_ = phi_2586_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_2597_ = _e158_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2597_ = _e158_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2597_ = _e158_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2597_ = _e158_.w;
                                                    break;
                                                }
                                            }
                                            let _e891_ = phi_2597_;
                                            let _e892_ = bitcast<u32>(_e891_);
                                            let _e893_ = (_e892_ & 2139095040u);
                                            let _e894_ = (_e893_ == 2139095040u);
                                            if _e894_ {
                                                if ((_e892_ & 2147483647u) > 2139095040u) {
                                                    phi_2663_ = 0f;
                                                } else {
                                                    if ((_e892_ & 2147483648u) == 0u) {
                                                        phi_2662_ = 8f;
                                                    } else {
                                                        phi_2662_ = 0f;
                                                    }
                                                    let _e911_ = phi_2662_;
                                                    phi_2663_ = _e911_;
                                                }
                                                let _e913_ = phi_2663_;
                                                phi_2722_ = _e913_;
                                            } else {
                                                if (_e891_ < 0f) {
                                                    phi_2721_ = 0f;
                                                } else {
                                                    if (_e891_ > 8f) {
                                                        phi_2720_ = 8f;
                                                    } else {
                                                        if _e894_ {
                                                            phi_2714_ = true;
                                                        } else {
                                                            phi_2714_ = (_e893_ == 0u);
                                                        }
                                                        let _e899_ = phi_2714_;
                                                        phi_2720_ = bitcast<f32>(select(_e892_, 0u, _e899_));
                                                    }
                                                    let _e903_ = phi_2720_;
                                                    phi_2721_ = _e903_;
                                                }
                                                let _e905_ = phi_2721_;
                                                phi_2722_ = _e905_;
                                            }
                                            let _e915_ = phi_2722_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_2733_ = _e165_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2733_ = _e165_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2733_ = _e165_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2733_ = _e165_.w;
                                                    break;
                                                }
                                            }
                                            let _e922_ = phi_2733_;
                                            let _e923_ = bitcast<u32>(_e922_);
                                            let _e924_ = (_e923_ & 2139095040u);
                                            let _e925_ = (_e924_ == 2139095040u);
                                            if _e925_ {
                                                if ((_e923_ & 2147483647u) > 2139095040u) {
                                                    phi_2800_ = 0f;
                                                } else {
                                                    if ((_e923_ & 2147483648u) == 0u) {
                                                        phi_2799_ = 5f;
                                                    } else {
                                                        phi_2799_ = -5f;
                                                    }
                                                    let _e942_ = phi_2799_;
                                                    phi_2800_ = _e942_;
                                                }
                                                let _e944_ = phi_2800_;
                                                phi_2859_ = _e944_;
                                            } else {
                                                if (_e922_ < -5f) {
                                                    phi_2858_ = -5f;
                                                } else {
                                                    if (_e922_ > 5f) {
                                                        phi_2857_ = 5f;
                                                    } else {
                                                        if _e925_ {
                                                            phi_2851_ = true;
                                                        } else {
                                                            phi_2851_ = (_e924_ == 0u);
                                                        }
                                                        let _e930_ = phi_2851_;
                                                        phi_2857_ = bitcast<f32>(select(_e923_, 0u, _e930_));
                                                    }
                                                    let _e934_ = phi_2857_;
                                                    phi_2858_ = _e934_;
                                                }
                                                let _e936_ = phi_2858_;
                                                phi_2859_ = _e936_;
                                            }
                                            let _e946_ = phi_2859_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_2870_ = _e172_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_2870_ = _e172_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_2870_ = _e172_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_2870_ = _e172_.w;
                                                    break;
                                                }
                                            }
                                            let _e953_ = phi_2870_;
                                            let _e954_ = bitcast<u32>(_e953_);
                                            let _e955_ = (_e954_ & 2139095040u);
                                            let _e956_ = (_e955_ == 2139095040u);
                                            if _e956_ {
                                                if ((_e954_ & 2147483647u) > 2139095040u) {
                                                    phi_2937_ = 0f;
                                                } else {
                                                    if ((_e954_ & 2147483648u) == 0u) {
                                                        phi_2936_ = 5f;
                                                    } else {
                                                        phi_2936_ = -5f;
                                                    }
                                                    let _e973_ = phi_2936_;
                                                    phi_2937_ = _e973_;
                                                }
                                                let _e975_ = phi_2937_;
                                                phi_2996_ = _e975_;
                                            } else {
                                                if (_e953_ < -5f) {
                                                    phi_2995_ = -5f;
                                                } else {
                                                    if (_e953_ > 5f) {
                                                        phi_2994_ = 5f;
                                                    } else {
                                                        if _e956_ {
                                                            phi_2988_ = true;
                                                        } else {
                                                            phi_2988_ = (_e955_ == 0u);
                                                        }
                                                        let _e961_ = phi_2988_;
                                                        phi_2994_ = bitcast<f32>(select(_e954_, 0u, _e961_));
                                                    }
                                                    let _e965_ = phi_2994_;
                                                    phi_2995_ = _e965_;
                                                }
                                                let _e967_ = phi_2995_;
                                                phi_2996_ = _e967_;
                                            }
                                            let _e977_ = phi_2996_;
                                            switch bitcast<i32>(_e853_) {
                                                case 0: {
                                                    phi_3007_ = _e179_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_3007_ = _e179_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_3007_ = _e179_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_3007_ = _e179_.w;
                                                    break;
                                                }
                                            }
                                            let _e984_ = phi_3007_;
                                            let _e985_ = bitcast<u32>(_e984_);
                                            let _e986_ = (_e985_ & 2139095040u);
                                            let _e987_ = (_e986_ == 2139095040u);
                                            if _e987_ {
                                                if ((_e985_ & 2147483647u) > 2139095040u) {
                                                    phi_3073_ = 0f;
                                                } else {
                                                    if ((_e985_ & 2147483648u) == 0u) {
                                                        phi_3072_ = 16f;
                                                    } else {
                                                        phi_3072_ = 0f;
                                                    }
                                                    let _e1004_ = phi_3072_;
                                                    phi_3073_ = _e1004_;
                                                }
                                                let _e1006_ = phi_3073_;
                                                phi_3132_ = _e1006_;
                                            } else {
                                                if (_e984_ < 0f) {
                                                    phi_3131_ = 0f;
                                                } else {
                                                    if (_e984_ > 16f) {
                                                        phi_3130_ = 16f;
                                                    } else {
                                                        if _e987_ {
                                                            phi_3124_ = true;
                                                        } else {
                                                            phi_3124_ = (_e986_ == 0u);
                                                        }
                                                        let _e992_ = phi_3124_;
                                                        phi_3130_ = bitcast<f32>(select(_e985_, 0u, _e992_));
                                                    }
                                                    let _e996_ = phi_3130_;
                                                    phi_3131_ = _e996_;
                                                }
                                                let _e998_ = phi_3131_;
                                                phi_3132_ = _e998_;
                                            }
                                            let _e1008_ = phi_3132_;
                                            if _e291_ {
                                                switch bitcast<i32>(_e853_) {
                                                    case 0: {
                                                        phi_3146_ = _e723_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3146_ = _e723_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3146_ = _e723_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3146_ = _e723_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1015_ = phi_3146_;
                                                phi_3147_ = _e1015_;
                                            } else {
                                                phi_3147_ = 0f;
                                            }
                                            let _e1017_ = phi_3147_;
                                            if _e291_ {
                                                if _e134_ {
                                                    phi_3165_ = f32();
                                                } else {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3164_ = _e721_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3164_ = _e721_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3164_ = _e721_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3164_ = _e721_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1024_ = phi_3164_;
                                                    phi_3165_ = _e1024_;
                                                }
                                                let _e1026_ = phi_3165_;
                                                phi_3166_ = _e1026_;
                                            } else {
                                                phi_3166_ = f32();
                                            }
                                            let _e1028_ = phi_3166_;
                                            let _e1030_ = select(_e1028_, 0f, select(true, _e134_, _e291_));
                                            if _e282_ {
                                                if (_e946_ == 0f) {
                                                    let _e1032_ = (_e977_ == 0f);
                                                    if _e1032_ {
                                                        phi_3184_ = (_e1008_ == 0f);
                                                    } else {
                                                        phi_3184_ = bool();
                                                    }
                                                    let _e1035_ = phi_3184_;
                                                    phi_3186_ = _e1035_;
                                                    phi_3187_ = select(true, false, _e1032_);
                                                } else {
                                                    phi_3186_ = bool();
                                                    phi_3187_ = true;
                                                }
                                                let _e1038_ = phi_3186_;
                                                let _e1040_ = phi_3187_;
                                                let _e1041_ = select(_e1038_, false, _e1040_);
                                                if _e1041_ {
                                                    phi_19400_ = _e833_;
                                                    phi_5822_ = vec4<f32>();
                                                    phi_5823_ = vec4<f32>();
                                                    phi_5824_ = vec4<f32>();
                                                    phi_5825_ = vec4<f32>();
                                                    phi_5826_ = vec4<f32>();
                                                    phi_5827_ = vec4<f32>();
                                                    phi_5828_ = vec4<f32>();
                                                    phi_5829_ = vec4<f32>();
                                                } else {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3205_ = _e800_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3205_ = _e800_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3205_ = _e800_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3205_ = _e800_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1048_ = phi_3205_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3216_ = _e798_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3216_ = _e798_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3216_ = _e798_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3216_ = _e798_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1055_ = phi_3216_;
                                                    let _e1056_ = bitcast<u32>(_e1048_);
                                                    let _e1057_ = (_e1056_ & 2139095040u);
                                                    let _e1058_ = (_e1057_ == 2139095040u);
                                                    if _e1058_ {
                                                        if ((_e1056_ & 2147483647u) > 2139095040u) {
                                                            phi_3283_ = 0f;
                                                        } else {
                                                            if ((_e1056_ & 2147483648u) == 0u) {
                                                                phi_3282_ = 64f;
                                                            } else {
                                                                phi_3282_ = -64f;
                                                            }
                                                            let _e1075_ = phi_3282_;
                                                            phi_3283_ = _e1075_;
                                                        }
                                                        let _e1077_ = phi_3283_;
                                                        phi_3342_ = _e1077_;
                                                    } else {
                                                        if (_e1048_ < -64f) {
                                                            phi_3341_ = -64f;
                                                        } else {
                                                            if (_e1048_ > 64f) {
                                                                phi_3340_ = 64f;
                                                            } else {
                                                                if _e1058_ {
                                                                    phi_3334_ = true;
                                                                } else {
                                                                    phi_3334_ = (_e1057_ == 0u);
                                                                }
                                                                let _e1063_ = phi_3334_;
                                                                phi_3340_ = bitcast<f32>(select(_e1056_, 0u, _e1063_));
                                                            }
                                                            let _e1067_ = phi_3340_;
                                                            phi_3341_ = _e1067_;
                                                        }
                                                        let _e1069_ = phi_3341_;
                                                        phi_3342_ = _e1069_;
                                                    }
                                                    let _e1079_ = phi_3342_;
                                                    let _e1080_ = bitcast<u32>(_e1055_);
                                                    let _e1081_ = (_e1080_ & 2139095040u);
                                                    let _e1082_ = (_e1081_ == 2139095040u);
                                                    if _e1082_ {
                                                        if ((_e1080_ & 2147483647u) > 2139095040u) {
                                                            phi_3409_ = 0f;
                                                        } else {
                                                            if ((_e1080_ & 2147483648u) == 0u) {
                                                                phi_3408_ = 64f;
                                                            } else {
                                                                phi_3408_ = -64f;
                                                            }
                                                            let _e1099_ = phi_3408_;
                                                            phi_3409_ = _e1099_;
                                                        }
                                                        let _e1101_ = phi_3409_;
                                                        phi_3468_ = _e1101_;
                                                    } else {
                                                        if (_e1055_ < -64f) {
                                                            phi_3467_ = -64f;
                                                        } else {
                                                            if (_e1055_ > 64f) {
                                                                phi_3466_ = 64f;
                                                            } else {
                                                                if _e1082_ {
                                                                    phi_3460_ = true;
                                                                } else {
                                                                    phi_3460_ = (_e1081_ == 0u);
                                                                }
                                                                let _e1087_ = phi_3460_;
                                                                phi_3466_ = bitcast<f32>(select(_e1080_, 0u, _e1087_));
                                                            }
                                                            let _e1091_ = phi_3466_;
                                                            phi_3467_ = _e1091_;
                                                        }
                                                        let _e1093_ = phi_3467_;
                                                        phi_3468_ = _e1093_;
                                                    }
                                                    let _e1103_ = phi_3468_;
                                                    let _e1106_ = ((_e946_ * _e1079_) + (_e977_ * _e1103_));
                                                    let _e1108_ = select(-5f, _e1106_, (_e1106_ >= -5f));
                                                    let _e1110_ = select(5f, _e1108_, (_e1108_ <= 5f));
                                                    let _e1112_ = bitcast<u32>((_e1110_ + 12582912f));
                                                    let _e1116_ = (_e1110_ - f32((bitcast<i32>(_e1112_) - 1262485504i)));
                                                    let _e1132_ = (_e884_ * (bitcast<f32>(((_e1112_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1116_)) * _e1116_)) * _e1116_)) * _e1116_)) * _e1116_))));
                                                    let _e1133_ = bitcast<u32>(_e1132_);
                                                    let _e1134_ = (_e1133_ & 2139095040u);
                                                    let _e1135_ = (_e1134_ == 2139095040u);
                                                    if _e1135_ {
                                                        if ((_e1133_ & 2147483647u) > 2139095040u) {
                                                            phi_3576_ = 0.00001f;
                                                        } else {
                                                            if ((_e1133_ & 2147483648u) == 0u) {
                                                                phi_3575_ = 64f;
                                                            } else {
                                                                phi_3575_ = 0.00001f;
                                                            }
                                                            let _e1152_ = phi_3575_;
                                                            phi_3576_ = _e1152_;
                                                        }
                                                        let _e1154_ = phi_3576_;
                                                        phi_3635_ = _e1154_;
                                                    } else {
                                                        if (_e1132_ < 0.00001f) {
                                                            phi_3634_ = 0.00001f;
                                                        } else {
                                                            if (_e1132_ > 64f) {
                                                                phi_3633_ = 64f;
                                                            } else {
                                                                if _e1135_ {
                                                                    phi_3627_ = true;
                                                                } else {
                                                                    phi_3627_ = (_e1134_ == 0u);
                                                                }
                                                                let _e1140_ = phi_3627_;
                                                                phi_3633_ = bitcast<f32>(select(_e1133_, 0u, _e1140_));
                                                            }
                                                            let _e1144_ = phi_3633_;
                                                            phi_3634_ = _e1144_;
                                                        }
                                                        let _e1146_ = phi_3634_;
                                                        phi_3635_ = _e1146_;
                                                    }
                                                    let _e1156_ = phi_3635_;
                                                    let _e1160_ = (_e915_ + (_e1008_ * select(0f, _e1079_, (_e1079_ > 0f))));
                                                    let _e1161_ = bitcast<u32>(_e1160_);
                                                    let _e1162_ = (_e1161_ & 2139095040u);
                                                    let _e1163_ = (_e1162_ == 2139095040u);
                                                    if _e1163_ {
                                                        if ((_e1161_ & 2147483647u) > 2139095040u) {
                                                            phi_3712_ = 0f;
                                                        } else {
                                                            if ((_e1161_ & 2147483648u) == 0u) {
                                                                phi_3711_ = 64f;
                                                            } else {
                                                                phi_3711_ = 0f;
                                                            }
                                                            let _e1180_ = phi_3711_;
                                                            phi_3712_ = _e1180_;
                                                        }
                                                        let _e1182_ = phi_3712_;
                                                        phi_3771_ = _e1182_;
                                                    } else {
                                                        if (_e1160_ < 0f) {
                                                            phi_3770_ = 0f;
                                                        } else {
                                                            if (_e1160_ > 64f) {
                                                                phi_3769_ = 64f;
                                                            } else {
                                                                if _e1163_ {
                                                                    phi_3763_ = true;
                                                                } else {
                                                                    phi_3763_ = (_e1162_ == 0u);
                                                                }
                                                                let _e1168_ = phi_3763_;
                                                                phi_3769_ = bitcast<f32>(select(_e1161_, 0u, _e1168_));
                                                            }
                                                            let _e1172_ = phi_3769_;
                                                            phi_3770_ = _e1172_;
                                                        }
                                                        let _e1174_ = phi_3770_;
                                                        phi_3771_ = _e1174_;
                                                    }
                                                    let _e1184_ = phi_3771_;
                                                    let _e1187_ = (1f + (_e1156_ * (_e1156_ + _e1184_)));
                                                    let _e1190_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1187_)));
                                                    let _e1194_ = (_e1190_ + (_e1190_ * (1f - (_e1187_ * _e1190_))));
                                                    let _e1198_ = (_e1194_ + (_e1194_ * (1f - (_e1187_ * _e1194_))));
                                                    let _e1199_ = (_e1156_ * _e1198_);
                                                    let _e1200_ = (_e1156_ * _e1199_);
                                                    if _e291_ {
                                                        let _e1201_ = (_e1199_ + _e1199_);
                                                        let _e1202_ = (_e1200_ + _e1200_);
                                                        phi_3801_ = type_20_(((_e1198_ + _e1198_) - 1f), -(_e1201_), _e1201_, (1f - _e1202_), (_e1201_ * _e1017_), (_e1202_ * _e1017_));
                                                    } else {
                                                        phi_3801_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1211_ = phi_3801_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3812_ = _e810_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3812_ = _e810_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3812_ = _e810_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3812_ = _e810_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1218_ = phi_3812_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_3823_ = _e817_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3823_ = _e817_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3823_ = _e817_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3823_ = _e817_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1225_ = phi_3823_;
                                                    let _e1227_ = (_e108_ & 255u);
                                                    let _e1229_ = (_e1227_ >> bitcast<u32>(1i));
                                                    let _e1231_ = ((_e1227_ & 1u) != 0u);
                                                    if _e1231_ {
                                                    } else {
                                                        let _e1232_ = (_e1229_ & 127u);
                                                        if (_e1232_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1232_] = _e1211_.member;
                                                        let _e1237_ = (128u + _e1232_);
                                                        if (_e1237_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1237_] = _e1211_.member_1_;
                                                        let _e1241_ = (256u + _e1232_);
                                                        if (_e1241_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1241_] = _e1211_.member_2_;
                                                        let _e1245_ = (384u + _e1232_);
                                                        if (_e1245_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1245_] = _e1211_.member_3_;
                                                        let _e1249_ = (512u + _e1232_);
                                                        if (_e1249_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1249_] = _e1211_.member_4_;
                                                        let _e1253_ = (640u + _e1232_);
                                                        if (_e1253_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1253_] = _e1211_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    if _e1231_ {
                                                        let _e1256_ = (_e1229_ & 127u);
                                                        if (_e1256_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1259_ = scan_scratch[_e1256_];
                                                        let _e1260_ = (128u + _e1256_);
                                                        if (_e1260_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1263_ = scan_scratch[_e1260_];
                                                        let _e1264_ = (256u + _e1256_);
                                                        if (_e1264_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1267_ = scan_scratch[_e1264_];
                                                        let _e1268_ = (384u + _e1256_);
                                                        if (_e1268_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1271_ = scan_scratch[_e1268_];
                                                        let _e1272_ = (512u + _e1256_);
                                                        if (_e1272_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1275_ = scan_scratch[_e1272_];
                                                        let _e1276_ = (640u + _e1256_);
                                                        if (_e1276_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1279_ = scan_scratch[_e1276_];
                                                        phi_3969_ = type_20_(((_e1211_.member * _e1259_) + (_e1211_.member_1_ * _e1267_)), ((_e1211_.member * _e1263_) + (_e1211_.member_1_ * _e1271_)), ((_e1211_.member_2_ * _e1259_) + (_e1211_.member_3_ * _e1267_)), ((_e1211_.member_2_ * _e1263_) + (_e1211_.member_3_ * _e1271_)), (((_e1211_.member * _e1275_) + (_e1211_.member_1_ * _e1279_)) + _e1211_.member_4_), (((_e1211_.member_2_ * _e1275_) + (_e1211_.member_3_ * _e1279_)) + _e1211_.member_5_));
                                                        phi_3970_ = type_20_(_e1259_, _e1263_, _e1267_, _e1271_, _e1275_, _e1279_);
                                                    } else {
                                                        phi_3969_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        phi_3970_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1309_ = phi_3969_;
                                                    let _e1311_ = phi_3970_;
                                                    workgroupBarrier();
                                                    if _e1231_ {
                                                        let _e1312_ = (_e1229_ & 127u);
                                                        if (_e1312_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1312_] = _e1309_.member;
                                                        let _e1317_ = (128u + _e1312_);
                                                        if (_e1317_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1317_] = _e1309_.member_1_;
                                                        let _e1321_ = (256u + _e1312_);
                                                        if (_e1321_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1321_] = _e1309_.member_2_;
                                                        let _e1325_ = (384u + _e1312_);
                                                        if (_e1325_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1325_] = _e1309_.member_3_;
                                                        let _e1329_ = (512u + _e1312_);
                                                        if (_e1329_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1329_] = _e1309_.member_4_;
                                                        let _e1333_ = (640u + _e1312_);
                                                        if (_e1333_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1333_] = _e1309_.member_5_;
                                                    }
                                                    workgroupBarrier();
                                                    let _e1336_ = (_e1227_ < 128u);
                                                    if _e1336_ {
                                                        let _e1337_ = (_e1227_ & 127u);
                                                        if (_e1337_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1340_ = scan_scratch[_e1337_];
                                                        let _e1341_ = (128u + _e1337_);
                                                        if (_e1341_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1344_ = scan_scratch[_e1341_];
                                                        let _e1345_ = (256u + _e1337_);
                                                        if (_e1345_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1348_ = scan_scratch[_e1345_];
                                                        let _e1349_ = (384u + _e1337_);
                                                        if (_e1349_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1352_ = scan_scratch[_e1349_];
                                                        let _e1353_ = (512u + _e1337_);
                                                        if (_e1353_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1356_ = scan_scratch[_e1353_];
                                                        let _e1357_ = (640u + _e1337_);
                                                        if (_e1357_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1360_ = scan_scratch[_e1357_];
                                                        phi_4076_ = type_20_(_e1340_, _e1344_, _e1348_, _e1352_, _e1356_, _e1360_);
                                                    } else {
                                                        phi_4076_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    }
                                                    let _e1363_ = phi_4076_;
                                                    phi_4078_ = 1u;
                                                    phi_4081_ = _e1363_;
                                                    loop {
                                                        let _e1365_ = phi_4078_;
                                                        let _e1367_ = phi_4081_;
                                                        let _e1368_ = (_e1365_ < 128u);
                                                        if _e1368_ {
                                                            if _e1336_ {
                                                                let _e1369_ = (_e1227_ >= _e1365_);
                                                                if _e1369_ {
                                                                    let _e1371_ = ((_e1227_ - _e1365_) & 127u);
                                                                    if (_e1371_ < 1024u) {
                                                                    } else {
                                                                        phi_18985_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1374_ = scan_scratch[_e1371_];
                                                                    let _e1375_ = (128u + _e1371_);
                                                                    if (_e1375_ < 1024u) {
                                                                    } else {
                                                                        phi_18985_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1378_ = scan_scratch[_e1375_];
                                                                    let _e1379_ = (256u + _e1371_);
                                                                    if (_e1379_ < 1024u) {
                                                                    } else {
                                                                        phi_18985_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1382_ = scan_scratch[_e1379_];
                                                                    let _e1383_ = (384u + _e1371_);
                                                                    if (_e1383_ < 1024u) {
                                                                    } else {
                                                                        phi_18985_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1386_ = scan_scratch[_e1383_];
                                                                    let _e1387_ = (512u + _e1371_);
                                                                    if (_e1387_ < 1024u) {
                                                                    } else {
                                                                        phi_18985_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1390_ = scan_scratch[_e1387_];
                                                                    let _e1391_ = (640u + _e1371_);
                                                                    if (_e1391_ < 1024u) {
                                                                    } else {
                                                                        phi_18985_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1394_ = scan_scratch[_e1391_];
                                                                    phi_4181_ = type_20_(((_e1367_.member * _e1374_) + (_e1367_.member_1_ * _e1382_)), ((_e1367_.member * _e1378_) + (_e1367_.member_1_ * _e1386_)), ((_e1367_.member_2_ * _e1374_) + (_e1367_.member_3_ * _e1382_)), ((_e1367_.member_2_ * _e1378_) + (_e1367_.member_3_ * _e1386_)), (((_e1367_.member * _e1390_) + (_e1367_.member_1_ * _e1394_)) + _e1367_.member_4_), (((_e1367_.member_2_ * _e1390_) + (_e1367_.member_3_ * _e1394_)) + _e1367_.member_5_));
                                                                } else {
                                                                    phi_4181_ = type_20_();
                                                                }
                                                                let _e1423_ = phi_4181_;
                                                                phi_4183_ = _e1423_;
                                                                phi_4184_ = select(true, false, _e1369_);
                                                            } else {
                                                                phi_4183_ = type_20_();
                                                                phi_4184_ = true;
                                                            }
                                                            let _e1426_ = phi_4183_;
                                                            let _e1428_ = phi_4184_;
                                                            if _e1428_ {
                                                                phi_4188_ = _e1367_;
                                                            } else {
                                                                phi_4188_ = _e1426_;
                                                            }
                                                            let _e1430_ = phi_4188_;
                                                            workgroupBarrier();
                                                            if _e1336_ {
                                                                let _e1431_ = (_e1227_ & 127u);
                                                                if (_e1431_ < 1024u) {
                                                                } else {
                                                                    phi_18985_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1431_] = _e1430_.member;
                                                                let _e1436_ = (128u + _e1431_);
                                                                if (_e1436_ < 1024u) {
                                                                } else {
                                                                    phi_18985_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1436_] = _e1430_.member_1_;
                                                                let _e1440_ = (256u + _e1431_);
                                                                if (_e1440_ < 1024u) {
                                                                } else {
                                                                    phi_18985_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1440_] = _e1430_.member_2_;
                                                                let _e1444_ = (384u + _e1431_);
                                                                if (_e1444_ < 1024u) {
                                                                } else {
                                                                    phi_18985_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1444_] = _e1430_.member_3_;
                                                                let _e1448_ = (512u + _e1431_);
                                                                if (_e1448_ < 1024u) {
                                                                } else {
                                                                    phi_18985_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1448_] = _e1430_.member_4_;
                                                                let _e1452_ = (640u + _e1431_);
                                                                if (_e1452_ < 1024u) {
                                                                } else {
                                                                    phi_18985_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1452_] = _e1430_.member_5_;
                                                                phi_4241_ = _e1430_;
                                                            } else {
                                                                phi_4241_ = _e1367_;
                                                            }
                                                            let _e1456_ = phi_4241_;
                                                            workgroupBarrier();
                                                            phi_4079_ = (_e1365_ << bitcast<u32>(1i));
                                                            phi_4082_ = _e1456_;
                                                        } else {
                                                            phi_4079_ = u32();
                                                            phi_4082_ = type_20_();
                                                        }
                                                        let _e1460_ = phi_4079_;
                                                        let _e1462_ = phi_4082_;
                                                        phi_4078_ = _e1460_;
                                                        phi_4081_ = _e1462_;
                                                        phi_18985_ = _e833_;
                                                        if !(_e1368_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e1465_ = phi_18985_;
                                                    phi_19432_ = _e1465_;
                                                    if _e1465_ {
                                                        break;
                                                    }
                                                    let _e1466_ = (_e1229_ == 0u);
                                                    if _e1466_ {
                                                        phi_4305_ = array<f32, 2>(_e1218_, _e1225_);
                                                    } else {
                                                        let _e1468_ = ((_e1229_ - 1u) & 127u);
                                                        if (_e1468_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1471_ = scan_scratch[_e1468_];
                                                        let _e1472_ = (128u + _e1468_);
                                                        if (_e1472_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1475_ = scan_scratch[_e1472_];
                                                        let _e1476_ = (256u + _e1468_);
                                                        if (_e1476_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1479_ = scan_scratch[_e1476_];
                                                        let _e1480_ = (384u + _e1468_);
                                                        if (_e1480_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1483_ = scan_scratch[_e1480_];
                                                        let _e1484_ = (512u + _e1468_);
                                                        if (_e1484_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1487_ = scan_scratch[_e1484_];
                                                        let _e1488_ = (640u + _e1468_);
                                                        if (_e1488_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e1491_ = scan_scratch[_e1488_];
                                                        phi_4305_ = array<f32, 2>((((_e1471_ * _e1218_) + (_e1475_ * _e1225_)) + _e1487_), (((_e1479_ * _e1218_) + (_e1483_ * _e1225_)) + _e1491_));
                                                    }
                                                    let _e1502_ = phi_4305_;
                                                    if _e1231_ {
                                                        phi_4328_ = array<f32, 2>((((_e1311_.member * _e1502_[0]) + (_e1311_.member_1_ * _e1502_[1])) + _e1311_.member_4_), (((_e1311_.member_2_ * _e1502_[0]) + (_e1311_.member_3_ * _e1502_[1])) + _e1311_.member_5_));
                                                    } else {
                                                        phi_4328_ = _e1502_;
                                                    }
                                                    let _e1521_ = phi_4328_;
                                                    workgroupBarrier();
                                                    let _e1522_ = (_e297_ == 0u);
                                                    if _e1522_ {
                                                        phi_4339_ = 0u;
                                                    } else {
                                                        if (_e297_ <= 256u) {
                                                            phi_4338_ = (_e297_ - 1u);
                                                        } else {
                                                            phi_4338_ = 255u;
                                                        }
                                                        let _e1526_ = phi_4338_;
                                                        phi_4339_ = _e1526_;
                                                    }
                                                    let _e1528_ = phi_4339_;
                                                    if _e1522_ {
                                                        if (_e1227_ == 0u) {
                                                            scan_scratch[0] = _e1218_;
                                                            scan_scratch[1] = _e1225_;
                                                        }
                                                    } else {
                                                        if (_e1227_ == _e1528_) {
                                                            let _e1546_ = bitcast<u32>((((_e1211_.member * _e1521_[0]) + (_e1211_.member_1_ * _e1521_[1])) + _e1211_.member_4_));
                                                            let _e1547_ = (_e1546_ & 2139095040u);
                                                            if (_e1547_ == 2139095040u) {
                                                                phi_4382_ = true;
                                                            } else {
                                                                phi_4382_ = (_e1547_ == 0u);
                                                            }
                                                            let _e1551_ = phi_4382_;
                                                            scan_scratch[0] = bitcast<f32>(select(_e1546_, 0u, _e1551_));
                                                            let _e1555_ = bitcast<u32>((((_e1211_.member_2_ * _e1521_[0]) + (_e1211_.member_3_ * _e1521_[1])) + _e1211_.member_5_));
                                                            let _e1556_ = (_e1555_ & 2139095040u);
                                                            if (_e1556_ == 2139095040u) {
                                                                phi_4399_ = true;
                                                            } else {
                                                                phi_4399_ = (_e1556_ == 0u);
                                                            }
                                                            let _e1560_ = phi_4399_;
                                                            scan_scratch[1] = bitcast<f32>(select(_e1555_, 0u, _e1560_));
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_4421_ = vec4<f32>(_e1521_[0], _e849_.y, _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4421_ = vec4<f32>(_e849_.x, _e1521_[0], _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4421_ = vec4<f32>(_e849_.x, _e849_.y, _e1521_[0], _e849_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4421_ = vec4<f32>(_e849_.x, _e849_.y, _e849_.z, _e1521_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1590_ = phi_4421_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_4433_ = vec4<f32>(_e1521_[1], _e847_.y, _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_4433_ = vec4<f32>(_e847_.x, _e1521_[1], _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_4433_ = vec4<f32>(_e847_.x, _e847_.y, _e1521_[1], _e847_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_4433_ = vec4<f32>(_e847_.x, _e847_.y, _e847_.z, _e1521_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e1614_ = phi_4433_;
                                                    if _e291_ {
                                                        let _e1615_ = (_e1017_ - _e1521_[1]);
                                                        let _e1619_ = bitcast<u32>(((_e1198_ * _e1521_[0]) + (_e1199_ * _e1615_)));
                                                        let _e1620_ = (_e1619_ & 2139095040u);
                                                        if (_e1620_ == 2139095040u) {
                                                            phi_4453_ = true;
                                                        } else {
                                                            phi_4453_ = (_e1620_ == 0u);
                                                        }
                                                        let _e1624_ = phi_4453_;
                                                        let _e1626_ = bitcast<f32>(select(_e1619_, 0u, _e1624_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4469_ = vec4<f32>(_e1626_, _e839_.y, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4469_ = vec4<f32>(_e839_.x, _e1626_, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4469_ = vec4<f32>(_e839_.x, _e839_.y, _e1626_, _e839_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4469_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e1626_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1649_ = phi_4469_;
                                                        let _e1654_ = bitcast<u32>(((_e1521_[1] + (_e1199_ * _e1521_[0])) + (_e1200_ * _e1615_)));
                                                        let _e1655_ = (_e1654_ & 2139095040u);
                                                        if (_e1655_ == 2139095040u) {
                                                            phi_4486_ = true;
                                                        } else {
                                                            phi_4486_ = (_e1655_ == 0u);
                                                        }
                                                        let _e1659_ = phi_4486_;
                                                        let _e1661_ = bitcast<f32>(select(_e1654_, 0u, _e1659_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4502_ = vec4<f32>(_e1661_, _e841_.y, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4502_ = vec4<f32>(_e841_.x, _e1661_, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4502_ = vec4<f32>(_e841_.x, _e841_.y, _e1661_, _e841_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4502_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e1661_);
                                                                break;
                                                            }
                                                        }
                                                        let _e1684_ = phi_4502_;
                                                        phi_4503_ = _e1649_;
                                                        phi_4504_ = _e1684_;
                                                    } else {
                                                        phi_4503_ = _e839_;
                                                        phi_4504_ = _e841_;
                                                    }
                                                    let _e1686_ = phi_4503_;
                                                    let _e1688_ = phi_4504_;
                                                    if _e134_ {
                                                        phi_19401_ = _e1465_;
                                                        phi_5818_ = _e835_;
                                                        phi_5819_ = _e837_;
                                                        phi_5820_ = _e843_;
                                                        phi_5821_ = _e845_;
                                                    } else {
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4518_ = _e799_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4518_ = _e799_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4518_ = _e799_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4518_ = _e799_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1695_ = phi_4518_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_4529_ = _e797_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_4529_ = _e797_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_4529_ = _e797_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_4529_ = _e797_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1702_ = phi_4529_;
                                                        let _e1703_ = bitcast<u32>(_e1695_);
                                                        let _e1704_ = (_e1703_ & 2139095040u);
                                                        let _e1705_ = (_e1704_ == 2139095040u);
                                                        if _e1705_ {
                                                            if ((_e1703_ & 2147483647u) > 2139095040u) {
                                                                phi_4596_ = 0f;
                                                            } else {
                                                                if ((_e1703_ & 2147483648u) == 0u) {
                                                                    phi_4595_ = 64f;
                                                                } else {
                                                                    phi_4595_ = -64f;
                                                                }
                                                                let _e1722_ = phi_4595_;
                                                                phi_4596_ = _e1722_;
                                                            }
                                                            let _e1724_ = phi_4596_;
                                                            phi_4655_ = _e1724_;
                                                        } else {
                                                            if (_e1695_ < -64f) {
                                                                phi_4654_ = -64f;
                                                            } else {
                                                                if (_e1695_ > 64f) {
                                                                    phi_4653_ = 64f;
                                                                } else {
                                                                    if _e1705_ {
                                                                        phi_4647_ = true;
                                                                    } else {
                                                                        phi_4647_ = (_e1704_ == 0u);
                                                                    }
                                                                    let _e1710_ = phi_4647_;
                                                                    phi_4653_ = bitcast<f32>(select(_e1703_, 0u, _e1710_));
                                                                }
                                                                let _e1714_ = phi_4653_;
                                                                phi_4654_ = _e1714_;
                                                            }
                                                            let _e1716_ = phi_4654_;
                                                            phi_4655_ = _e1716_;
                                                        }
                                                        let _e1726_ = phi_4655_;
                                                        let _e1727_ = bitcast<u32>(_e1702_);
                                                        let _e1728_ = (_e1727_ & 2139095040u);
                                                        let _e1729_ = (_e1728_ == 2139095040u);
                                                        if _e1729_ {
                                                            if ((_e1727_ & 2147483647u) > 2139095040u) {
                                                                phi_4722_ = 0f;
                                                            } else {
                                                                if ((_e1727_ & 2147483648u) == 0u) {
                                                                    phi_4721_ = 64f;
                                                                } else {
                                                                    phi_4721_ = -64f;
                                                                }
                                                                let _e1746_ = phi_4721_;
                                                                phi_4722_ = _e1746_;
                                                            }
                                                            let _e1748_ = phi_4722_;
                                                            phi_4781_ = _e1748_;
                                                        } else {
                                                            if (_e1702_ < -64f) {
                                                                phi_4780_ = -64f;
                                                            } else {
                                                                if (_e1702_ > 64f) {
                                                                    phi_4779_ = 64f;
                                                                } else {
                                                                    if _e1729_ {
                                                                        phi_4773_ = true;
                                                                    } else {
                                                                        phi_4773_ = (_e1728_ == 0u);
                                                                    }
                                                                    let _e1734_ = phi_4773_;
                                                                    phi_4779_ = bitcast<f32>(select(_e1727_, 0u, _e1734_));
                                                                }
                                                                let _e1738_ = phi_4779_;
                                                                phi_4780_ = _e1738_;
                                                            }
                                                            let _e1740_ = phi_4780_;
                                                            phi_4781_ = _e1740_;
                                                        }
                                                        let _e1750_ = phi_4781_;
                                                        let _e1753_ = ((_e946_ * _e1726_) + (_e977_ * _e1750_));
                                                        let _e1755_ = select(-5f, _e1753_, (_e1753_ >= -5f));
                                                        let _e1757_ = select(5f, _e1755_, (_e1755_ <= 5f));
                                                        let _e1759_ = bitcast<u32>((_e1757_ + 12582912f));
                                                        let _e1763_ = (_e1757_ - f32((bitcast<i32>(_e1759_) - 1262485504i)));
                                                        let _e1779_ = (_e884_ * (bitcast<f32>(((_e1759_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1763_)) * _e1763_)) * _e1763_)) * _e1763_)) * _e1763_))));
                                                        let _e1780_ = bitcast<u32>(_e1779_);
                                                        let _e1781_ = (_e1780_ & 2139095040u);
                                                        let _e1782_ = (_e1781_ == 2139095040u);
                                                        if _e1782_ {
                                                            if ((_e1780_ & 2147483647u) > 2139095040u) {
                                                                phi_4889_ = 0.00001f;
                                                            } else {
                                                                if ((_e1780_ & 2147483648u) == 0u) {
                                                                    phi_4888_ = 64f;
                                                                } else {
                                                                    phi_4888_ = 0.00001f;
                                                                }
                                                                let _e1799_ = phi_4888_;
                                                                phi_4889_ = _e1799_;
                                                            }
                                                            let _e1801_ = phi_4889_;
                                                            phi_4948_ = _e1801_;
                                                        } else {
                                                            if (_e1779_ < 0.00001f) {
                                                                phi_4947_ = 0.00001f;
                                                            } else {
                                                                if (_e1779_ > 64f) {
                                                                    phi_4946_ = 64f;
                                                                } else {
                                                                    if _e1782_ {
                                                                        phi_4940_ = true;
                                                                    } else {
                                                                        phi_4940_ = (_e1781_ == 0u);
                                                                    }
                                                                    let _e1787_ = phi_4940_;
                                                                    phi_4946_ = bitcast<f32>(select(_e1780_, 0u, _e1787_));
                                                                }
                                                                let _e1791_ = phi_4946_;
                                                                phi_4947_ = _e1791_;
                                                            }
                                                            let _e1793_ = phi_4947_;
                                                            phi_4948_ = _e1793_;
                                                        }
                                                        let _e1803_ = phi_4948_;
                                                        let _e1807_ = (_e915_ + (_e1008_ * select(0f, _e1726_, (_e1726_ > 0f))));
                                                        let _e1808_ = bitcast<u32>(_e1807_);
                                                        let _e1809_ = (_e1808_ & 2139095040u);
                                                        let _e1810_ = (_e1809_ == 2139095040u);
                                                        if _e1810_ {
                                                            if ((_e1808_ & 2147483647u) > 2139095040u) {
                                                                phi_5025_ = 0f;
                                                            } else {
                                                                if ((_e1808_ & 2147483648u) == 0u) {
                                                                    phi_5024_ = 64f;
                                                                } else {
                                                                    phi_5024_ = 0f;
                                                                }
                                                                let _e1827_ = phi_5024_;
                                                                phi_5025_ = _e1827_;
                                                            }
                                                            let _e1829_ = phi_5025_;
                                                            phi_5084_ = _e1829_;
                                                        } else {
                                                            if (_e1807_ < 0f) {
                                                                phi_5083_ = 0f;
                                                            } else {
                                                                if (_e1807_ > 64f) {
                                                                    phi_5082_ = 64f;
                                                                } else {
                                                                    if _e1810_ {
                                                                        phi_5076_ = true;
                                                                    } else {
                                                                        phi_5076_ = (_e1809_ == 0u);
                                                                    }
                                                                    let _e1815_ = phi_5076_;
                                                                    phi_5082_ = bitcast<f32>(select(_e1808_, 0u, _e1815_));
                                                                }
                                                                let _e1819_ = phi_5082_;
                                                                phi_5083_ = _e1819_;
                                                            }
                                                            let _e1821_ = phi_5083_;
                                                            phi_5084_ = _e1821_;
                                                        }
                                                        let _e1831_ = phi_5084_;
                                                        let _e1834_ = (1f + (_e1803_ * (_e1803_ + _e1831_)));
                                                        let _e1837_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1834_)));
                                                        let _e1841_ = (_e1837_ + (_e1837_ * (1f - (_e1834_ * _e1837_))));
                                                        let _e1845_ = (_e1841_ + (_e1841_ * (1f - (_e1834_ * _e1841_))));
                                                        let _e1846_ = (_e1803_ * _e1845_);
                                                        let _e1847_ = (_e1803_ * _e1846_);
                                                        if _e291_ {
                                                            let _e1848_ = (_e1846_ + _e1846_);
                                                            let _e1849_ = (_e1847_ + _e1847_);
                                                            phi_5114_ = type_20_(((_e1845_ + _e1845_) - 1f), -(_e1848_), _e1848_, (1f - _e1849_), (_e1848_ * _e1030_), (_e1849_ * _e1030_));
                                                        } else {
                                                            phi_5114_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1858_ = phi_5114_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_5125_ = _e824_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5125_ = _e824_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5125_ = _e824_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5125_ = _e824_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1865_ = phi_5125_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_5136_ = _e831_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5136_ = _e831_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5136_ = _e831_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5136_ = _e831_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1872_ = phi_5136_;
                                                        if _e1231_ {
                                                        } else {
                                                            let _e1874_ = (_e1229_ & 127u);
                                                            if (_e1874_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1874_] = _e1858_.member;
                                                            let _e1879_ = (128u + _e1874_);
                                                            if (_e1879_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1879_] = _e1858_.member_1_;
                                                            let _e1883_ = (256u + _e1874_);
                                                            if (_e1883_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1883_] = _e1858_.member_2_;
                                                            let _e1887_ = (384u + _e1874_);
                                                            if (_e1887_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1887_] = _e1858_.member_3_;
                                                            let _e1891_ = (512u + _e1874_);
                                                            if (_e1891_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1891_] = _e1858_.member_4_;
                                                            let _e1895_ = (640u + _e1874_);
                                                            if (_e1895_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1895_] = _e1858_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1231_ {
                                                            let _e1898_ = (_e1229_ & 127u);
                                                            if (_e1898_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1901_ = scan_scratch[_e1898_];
                                                            let _e1902_ = (128u + _e1898_);
                                                            if (_e1902_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1905_ = scan_scratch[_e1902_];
                                                            let _e1906_ = (256u + _e1898_);
                                                            if (_e1906_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1909_ = scan_scratch[_e1906_];
                                                            let _e1910_ = (384u + _e1898_);
                                                            if (_e1910_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1913_ = scan_scratch[_e1910_];
                                                            let _e1914_ = (512u + _e1898_);
                                                            if (_e1914_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1917_ = scan_scratch[_e1914_];
                                                            let _e1918_ = (640u + _e1898_);
                                                            if (_e1918_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1921_ = scan_scratch[_e1918_];
                                                            phi_5282_ = type_20_(((_e1858_.member * _e1901_) + (_e1858_.member_1_ * _e1909_)), ((_e1858_.member * _e1905_) + (_e1858_.member_1_ * _e1913_)), ((_e1858_.member_2_ * _e1901_) + (_e1858_.member_3_ * _e1909_)), ((_e1858_.member_2_ * _e1905_) + (_e1858_.member_3_ * _e1913_)), (((_e1858_.member * _e1917_) + (_e1858_.member_1_ * _e1921_)) + _e1858_.member_4_), (((_e1858_.member_2_ * _e1917_) + (_e1858_.member_3_ * _e1921_)) + _e1858_.member_5_));
                                                            phi_5283_ = type_20_(_e1901_, _e1905_, _e1909_, _e1913_, _e1917_, _e1921_);
                                                        } else {
                                                            phi_5282_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            phi_5283_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e1951_ = phi_5282_;
                                                        let _e1953_ = phi_5283_;
                                                        workgroupBarrier();
                                                        if _e1231_ {
                                                            let _e1954_ = (_e1229_ & 127u);
                                                            if (_e1954_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1954_] = _e1951_.member;
                                                            let _e1959_ = (128u + _e1954_);
                                                            if (_e1959_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1959_] = _e1951_.member_1_;
                                                            let _e1963_ = (256u + _e1954_);
                                                            if (_e1963_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1963_] = _e1951_.member_2_;
                                                            let _e1967_ = (384u + _e1954_);
                                                            if (_e1967_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1967_] = _e1951_.member_3_;
                                                            let _e1971_ = (512u + _e1954_);
                                                            if (_e1971_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1971_] = _e1951_.member_4_;
                                                            let _e1975_ = (640u + _e1954_);
                                                            if (_e1975_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1975_] = _e1951_.member_5_;
                                                        }
                                                        workgroupBarrier();
                                                        if _e1336_ {
                                                            let _e1978_ = (_e1227_ & 127u);
                                                            if (_e1978_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1981_ = scan_scratch[_e1978_];
                                                            let _e1982_ = (128u + _e1978_);
                                                            if (_e1982_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1985_ = scan_scratch[_e1982_];
                                                            let _e1986_ = (256u + _e1978_);
                                                            if (_e1986_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1989_ = scan_scratch[_e1986_];
                                                            let _e1990_ = (384u + _e1978_);
                                                            if (_e1990_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1993_ = scan_scratch[_e1990_];
                                                            let _e1994_ = (512u + _e1978_);
                                                            if (_e1994_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e1997_ = scan_scratch[_e1994_];
                                                            let _e1998_ = (640u + _e1978_);
                                                            if (_e1998_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2001_ = scan_scratch[_e1998_];
                                                            phi_5389_ = type_20_(_e1981_, _e1985_, _e1989_, _e1993_, _e1997_, _e2001_);
                                                        } else {
                                                            phi_5389_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                        }
                                                        let _e2004_ = phi_5389_;
                                                        phi_5391_ = 1u;
                                                        phi_5394_ = _e2004_;
                                                        loop {
                                                            let _e2006_ = phi_5391_;
                                                            let _e2008_ = phi_5394_;
                                                            let _e2009_ = (_e2006_ < 128u);
                                                            if _e2009_ {
                                                                if _e1336_ {
                                                                    let _e2010_ = (_e1227_ >= _e2006_);
                                                                    if _e2010_ {
                                                                        let _e2012_ = ((_e1227_ - _e2006_) & 127u);
                                                                        if (_e2012_ < 1024u) {
                                                                        } else {
                                                                            phi_19278_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2015_ = scan_scratch[_e2012_];
                                                                        let _e2016_ = (128u + _e2012_);
                                                                        if (_e2016_ < 1024u) {
                                                                        } else {
                                                                            phi_19278_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2019_ = scan_scratch[_e2016_];
                                                                        let _e2020_ = (256u + _e2012_);
                                                                        if (_e2020_ < 1024u) {
                                                                        } else {
                                                                            phi_19278_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2023_ = scan_scratch[_e2020_];
                                                                        let _e2024_ = (384u + _e2012_);
                                                                        if (_e2024_ < 1024u) {
                                                                        } else {
                                                                            phi_19278_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2027_ = scan_scratch[_e2024_];
                                                                        let _e2028_ = (512u + _e2012_);
                                                                        if (_e2028_ < 1024u) {
                                                                        } else {
                                                                            phi_19278_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2031_ = scan_scratch[_e2028_];
                                                                        let _e2032_ = (640u + _e2012_);
                                                                        if (_e2032_ < 1024u) {
                                                                        } else {
                                                                            phi_19278_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2035_ = scan_scratch[_e2032_];
                                                                        phi_5494_ = type_20_(((_e2008_.member * _e2015_) + (_e2008_.member_1_ * _e2023_)), ((_e2008_.member * _e2019_) + (_e2008_.member_1_ * _e2027_)), ((_e2008_.member_2_ * _e2015_) + (_e2008_.member_3_ * _e2023_)), ((_e2008_.member_2_ * _e2019_) + (_e2008_.member_3_ * _e2027_)), (((_e2008_.member * _e2031_) + (_e2008_.member_1_ * _e2035_)) + _e2008_.member_4_), (((_e2008_.member_2_ * _e2031_) + (_e2008_.member_3_ * _e2035_)) + _e2008_.member_5_));
                                                                    } else {
                                                                        phi_5494_ = type_20_();
                                                                    }
                                                                    let _e2064_ = phi_5494_;
                                                                    phi_5496_ = _e2064_;
                                                                    phi_5497_ = select(true, false, _e2010_);
                                                                } else {
                                                                    phi_5496_ = type_20_();
                                                                    phi_5497_ = true;
                                                                }
                                                                let _e2067_ = phi_5496_;
                                                                let _e2069_ = phi_5497_;
                                                                if _e2069_ {
                                                                    phi_5501_ = _e2008_;
                                                                } else {
                                                                    phi_5501_ = _e2067_;
                                                                }
                                                                let _e2071_ = phi_5501_;
                                                                workgroupBarrier();
                                                                if _e1336_ {
                                                                    let _e2072_ = (_e1227_ & 127u);
                                                                    if (_e2072_ < 1024u) {
                                                                    } else {
                                                                        phi_19278_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2072_] = _e2071_.member;
                                                                    let _e2077_ = (128u + _e2072_);
                                                                    if (_e2077_ < 1024u) {
                                                                    } else {
                                                                        phi_19278_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2077_] = _e2071_.member_1_;
                                                                    let _e2081_ = (256u + _e2072_);
                                                                    if (_e2081_ < 1024u) {
                                                                    } else {
                                                                        phi_19278_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2081_] = _e2071_.member_2_;
                                                                    let _e2085_ = (384u + _e2072_);
                                                                    if (_e2085_ < 1024u) {
                                                                    } else {
                                                                        phi_19278_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2085_] = _e2071_.member_3_;
                                                                    let _e2089_ = (512u + _e2072_);
                                                                    if (_e2089_ < 1024u) {
                                                                    } else {
                                                                        phi_19278_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2089_] = _e2071_.member_4_;
                                                                    let _e2093_ = (640u + _e2072_);
                                                                    if (_e2093_ < 1024u) {
                                                                    } else {
                                                                        phi_19278_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2093_] = _e2071_.member_5_;
                                                                    phi_5554_ = _e2071_;
                                                                } else {
                                                                    phi_5554_ = _e2008_;
                                                                }
                                                                let _e2097_ = phi_5554_;
                                                                workgroupBarrier();
                                                                phi_5392_ = (_e2006_ << bitcast<u32>(1i));
                                                                phi_5395_ = _e2097_;
                                                            } else {
                                                                phi_5392_ = u32();
                                                                phi_5395_ = type_20_();
                                                            }
                                                            let _e2101_ = phi_5392_;
                                                            let _e2103_ = phi_5395_;
                                                            phi_5391_ = _e2101_;
                                                            phi_5394_ = _e2103_;
                                                            phi_19278_ = _e1465_;
                                                            if !(_e2009_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e2106_ = phi_19278_;
                                                        phi_19432_ = _e2106_;
                                                        if _e2106_ {
                                                            break;
                                                        }
                                                        if _e1466_ {
                                                            phi_5618_ = array<f32, 2>(_e1865_, _e1872_);
                                                        } else {
                                                            let _e2108_ = ((_e1229_ - 1u) & 127u);
                                                            if (_e2108_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2111_ = scan_scratch[_e2108_];
                                                            let _e2112_ = (128u + _e2108_);
                                                            if (_e2112_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2115_ = scan_scratch[_e2112_];
                                                            let _e2116_ = (256u + _e2108_);
                                                            if (_e2116_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2119_ = scan_scratch[_e2116_];
                                                            let _e2120_ = (384u + _e2108_);
                                                            if (_e2120_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2123_ = scan_scratch[_e2120_];
                                                            let _e2124_ = (512u + _e2108_);
                                                            if (_e2124_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2127_ = scan_scratch[_e2124_];
                                                            let _e2128_ = (640u + _e2108_);
                                                            if (_e2128_ < 1024u) {
                                                            } else {
                                                                phi_19432_ = true;
                                                                break;
                                                            }
                                                            let _e2131_ = scan_scratch[_e2128_];
                                                            phi_5618_ = array<f32, 2>((((_e2111_ * _e1865_) + (_e2115_ * _e1872_)) + _e2127_), (((_e2119_ * _e1865_) + (_e2123_ * _e1872_)) + _e2131_));
                                                        }
                                                        let _e2142_ = phi_5618_;
                                                        if _e1231_ {
                                                            phi_5641_ = array<f32, 2>((((_e1953_.member * _e2142_[0]) + (_e1953_.member_1_ * _e2142_[1])) + _e1953_.member_4_), (((_e1953_.member_2_ * _e2142_[0]) + (_e1953_.member_3_ * _e2142_[1])) + _e1953_.member_5_));
                                                        } else {
                                                            phi_5641_ = _e2142_;
                                                        }
                                                        let _e2161_ = phi_5641_;
                                                        workgroupBarrier();
                                                        if _e1522_ {
                                                            phi_5652_ = 0u;
                                                        } else {
                                                            if (_e297_ <= 256u) {
                                                                phi_5651_ = (_e297_ - 1u);
                                                            } else {
                                                                phi_5651_ = 255u;
                                                            }
                                                            let _e2165_ = phi_5651_;
                                                            phi_5652_ = _e2165_;
                                                        }
                                                        let _e2167_ = phi_5652_;
                                                        if _e1522_ {
                                                            if (_e1227_ == 0u) {
                                                                scan_scratch[0] = _e1865_;
                                                                scan_scratch[1] = _e1872_;
                                                            }
                                                        } else {
                                                            if (_e1227_ == _e2167_) {
                                                                let _e2185_ = bitcast<u32>((((_e1858_.member * _e2161_[0]) + (_e1858_.member_1_ * _e2161_[1])) + _e1858_.member_4_));
                                                                let _e2186_ = (_e2185_ & 2139095040u);
                                                                if (_e2186_ == 2139095040u) {
                                                                    phi_5695_ = true;
                                                                } else {
                                                                    phi_5695_ = (_e2186_ == 0u);
                                                                }
                                                                let _e2190_ = phi_5695_;
                                                                scan_scratch[0] = bitcast<f32>(select(_e2185_, 0u, _e2190_));
                                                                let _e2194_ = bitcast<u32>((((_e1858_.member_2_ * _e2161_[0]) + (_e1858_.member_3_ * _e2161_[1])) + _e1858_.member_5_));
                                                                let _e2195_ = (_e2194_ & 2139095040u);
                                                                if (_e2195_ == 2139095040u) {
                                                                    phi_5712_ = true;
                                                                } else {
                                                                    phi_5712_ = (_e2195_ == 0u);
                                                                }
                                                                let _e2199_ = phi_5712_;
                                                                scan_scratch[1] = bitcast<f32>(select(_e2194_, 0u, _e2199_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_5734_ = vec4<f32>(_e2161_[0], _e845_.y, _e845_.z, _e845_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5734_ = vec4<f32>(_e845_.x, _e2161_[0], _e845_.z, _e845_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5734_ = vec4<f32>(_e845_.x, _e845_.y, _e2161_[0], _e845_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5734_ = vec4<f32>(_e845_.x, _e845_.y, _e845_.z, _e2161_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2229_ = phi_5734_;
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_5746_ = vec4<f32>(_e2161_[1], _e843_.y, _e843_.z, _e843_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_5746_ = vec4<f32>(_e843_.x, _e2161_[1], _e843_.z, _e843_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_5746_ = vec4<f32>(_e843_.x, _e843_.y, _e2161_[1], _e843_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_5746_ = vec4<f32>(_e843_.x, _e843_.y, _e843_.z, _e2161_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e2253_ = phi_5746_;
                                                        if _e291_ {
                                                            let _e2254_ = (_e1030_ - _e2161_[1]);
                                                            let _e2258_ = bitcast<u32>(((_e1845_ * _e2161_[0]) + (_e1846_ * _e2254_)));
                                                            let _e2259_ = (_e2258_ & 2139095040u);
                                                            if (_e2259_ == 2139095040u) {
                                                                phi_5766_ = true;
                                                            } else {
                                                                phi_5766_ = (_e2259_ == 0u);
                                                            }
                                                            let _e2263_ = phi_5766_;
                                                            let _e2265_ = bitcast<f32>(select(_e2258_, 0u, _e2263_));
                                                            switch bitcast<i32>(_e853_) {
                                                                case 0: {
                                                                    phi_5782_ = vec4<f32>(_e2265_, _e835_.y, _e835_.z, _e835_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5782_ = vec4<f32>(_e835_.x, _e2265_, _e835_.z, _e835_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5782_ = vec4<f32>(_e835_.x, _e835_.y, _e2265_, _e835_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5782_ = vec4<f32>(_e835_.x, _e835_.y, _e835_.z, _e2265_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2288_ = phi_5782_;
                                                            let _e2293_ = bitcast<u32>(((_e2161_[1] + (_e1846_ * _e2161_[0])) + (_e1847_ * _e2254_)));
                                                            let _e2294_ = (_e2293_ & 2139095040u);
                                                            if (_e2294_ == 2139095040u) {
                                                                phi_5799_ = true;
                                                            } else {
                                                                phi_5799_ = (_e2294_ == 0u);
                                                            }
                                                            let _e2298_ = phi_5799_;
                                                            let _e2300_ = bitcast<f32>(select(_e2293_, 0u, _e2298_));
                                                            switch bitcast<i32>(_e853_) {
                                                                case 0: {
                                                                    phi_5815_ = vec4<f32>(_e2300_, _e837_.y, _e837_.z, _e837_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_5815_ = vec4<f32>(_e837_.x, _e2300_, _e837_.z, _e837_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_5815_ = vec4<f32>(_e837_.x, _e837_.y, _e2300_, _e837_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_5815_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e2300_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2323_ = phi_5815_;
                                                            phi_5816_ = _e2288_;
                                                            phi_5817_ = _e2323_;
                                                        } else {
                                                            phi_5816_ = _e835_;
                                                            phi_5817_ = _e837_;
                                                        }
                                                        let _e2325_ = phi_5816_;
                                                        let _e2327_ = phi_5817_;
                                                        phi_19401_ = _e2106_;
                                                        phi_5818_ = _e2325_;
                                                        phi_5819_ = _e2327_;
                                                        phi_5820_ = _e2253_;
                                                        phi_5821_ = _e2229_;
                                                    }
                                                    let _e2329_ = phi_19401_;
                                                    let _e2331_ = phi_5818_;
                                                    let _e2333_ = phi_5819_;
                                                    let _e2335_ = phi_5820_;
                                                    let _e2337_ = phi_5821_;
                                                    phi_19400_ = _e2329_;
                                                    phi_5822_ = _e2331_;
                                                    phi_5823_ = _e2333_;
                                                    phi_5824_ = _e1686_;
                                                    phi_5825_ = _e1688_;
                                                    phi_5826_ = _e2335_;
                                                    phi_5827_ = _e2337_;
                                                    phi_5828_ = _e1614_;
                                                    phi_5829_ = _e1590_;
                                                }
                                                let _e2339_ = phi_19400_;
                                                let _e2341_ = phi_5822_;
                                                let _e2343_ = phi_5823_;
                                                let _e2345_ = phi_5824_;
                                                let _e2347_ = phi_5825_;
                                                let _e2349_ = phi_5826_;
                                                let _e2351_ = phi_5827_;
                                                let _e2353_ = phi_5828_;
                                                let _e2355_ = phi_5829_;
                                                phi_19399_ = _e2339_;
                                                phi_5830_ = _e2341_;
                                                phi_5831_ = _e2343_;
                                                phi_5832_ = _e2345_;
                                                phi_5833_ = _e2347_;
                                                phi_5834_ = _e2349_;
                                                phi_5835_ = _e2351_;
                                                phi_5836_ = _e2353_;
                                                phi_5837_ = _e2355_;
                                                phi_5838_ = _e1041_;
                                            } else {
                                                phi_19399_ = _e833_;
                                                phi_5830_ = vec4<f32>();
                                                phi_5831_ = vec4<f32>();
                                                phi_5832_ = vec4<f32>();
                                                phi_5833_ = vec4<f32>();
                                                phi_5834_ = vec4<f32>();
                                                phi_5835_ = vec4<f32>();
                                                phi_5836_ = vec4<f32>();
                                                phi_5837_ = vec4<f32>();
                                                phi_5838_ = true;
                                            }
                                            let _e2357_ = phi_19399_;
                                            let _e2359_ = phi_5830_;
                                            let _e2361_ = phi_5831_;
                                            let _e2363_ = phi_5832_;
                                            let _e2365_ = phi_5833_;
                                            let _e2367_ = phi_5834_;
                                            let _e2369_ = phi_5835_;
                                            let _e2371_ = phi_5836_;
                                            let _e2373_ = phi_5837_;
                                            let _e2375_ = phi_5838_;
                                            if _e2375_ {
                                                let _e2378_ = (1f + (_e884_ * (_e884_ + _e915_)));
                                                let _e2381_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2378_)));
                                                let _e2385_ = (_e2381_ + (_e2381_ * (1f - (_e2378_ * _e2381_))));
                                                let _e2389_ = (_e2385_ + (_e2385_ * (1f - (_e2378_ * _e2385_))));
                                                let _e2390_ = (_e884_ * _e2389_);
                                                let _e2391_ = (_e884_ * _e2390_);
                                                if _e134_ {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_5871_ = _e810_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_5871_ = _e810_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_5871_ = _e810_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_5871_ = _e810_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2864_ = phi_5871_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_5882_ = _e817_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_5882_ = _e817_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_5882_ = _e817_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_5882_ = _e817_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2871_ = phi_5882_;
                                                    let _e2873_ = (_e108_ & 255u);
                                                    let _e2874_ = (_e2390_ + _e2390_);
                                                    let _e2875_ = (_e2391_ + _e2391_);
                                                    let _e2877_ = ((_e2389_ + _e2389_) - 1f);
                                                    let _e2878_ = -(_e2874_);
                                                    let _e2879_ = (1f - _e2875_);
                                                    if _e291_ {
                                                        phi_5895_ = (_e2874_ * _e1017_);
                                                    } else {
                                                        phi_5895_ = 0f;
                                                    }
                                                    let _e2882_ = phi_5895_;
                                                    if _e291_ {
                                                        phi_5900_ = (_e2875_ * _e1017_);
                                                    } else {
                                                        phi_5900_ = 0f;
                                                    }
                                                    let _e2885_ = phi_5900_;
                                                    let _e2886_ = (_e2873_ == 0u);
                                                    if _e2886_ {
                                                        if (_e297_ > 0u) {
                                                            phi_5917_ = (_e2885_ + ((_e2874_ * _e2864_) + (_e2879_ * _e2871_)));
                                                            phi_5918_ = (_e2882_ + ((_e2877_ * _e2864_) + (_e2878_ * _e2871_)));
                                                        } else {
                                                            phi_5917_ = _e2885_;
                                                            phi_5918_ = _e2882_;
                                                        }
                                                        let _e2897_ = phi_5917_;
                                                        let _e2899_ = phi_5918_;
                                                        phi_5919_ = _e2897_;
                                                        phi_5920_ = _e2899_;
                                                    } else {
                                                        phi_5919_ = _e2885_;
                                                        phi_5920_ = _e2882_;
                                                    }
                                                    let _e2901_ = phi_5919_;
                                                    let _e2903_ = phi_5920_;
                                                    let _e2904_ = (_e2873_ < 1024u);
                                                    if _e2904_ {
                                                    } else {
                                                        phi_19432_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2873_] = _e2903_;
                                                    let _e2906_ = (256u + _e2873_);
                                                    let _e2907_ = (_e2906_ < 1024u);
                                                    if _e2907_ {
                                                    } else {
                                                        phi_19432_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2906_] = _e2901_;
                                                    workgroupBarrier();
                                                    phi_5935_ = _e2879_;
                                                    phi_5938_ = _e2874_;
                                                    phi_5940_ = _e2878_;
                                                    phi_5942_ = _e2877_;
                                                    phi_5944_ = 1u;
                                                    phi_5946_ = _e2901_;
                                                    phi_5948_ = _e2903_;
                                                    loop {
                                                        let _e2910_ = phi_5935_;
                                                        let _e2912_ = phi_5938_;
                                                        let _e2914_ = phi_5940_;
                                                        let _e2916_ = phi_5942_;
                                                        let _e2918_ = phi_5944_;
                                                        let _e2920_ = phi_5946_;
                                                        let _e2922_ = phi_5948_;
                                                        let _e2923_ = (_e2918_ < 256u);
                                                        if _e2923_ {
                                                            if (_e2873_ >= _e2918_) {
                                                                let _e2926_ = ((_e2873_ - _e2918_) & 255u);
                                                                if (_e2926_ < 1024u) {
                                                                } else {
                                                                    phi_19422_ = true;
                                                                    break;
                                                                }
                                                                let _e2929_ = scan_scratch[_e2926_];
                                                                let _e2930_ = (256u + _e2926_);
                                                                if (_e2930_ < 1024u) {
                                                                } else {
                                                                    phi_19422_ = true;
                                                                    break;
                                                                }
                                                                let _e2933_ = scan_scratch[_e2930_];
                                                                phi_5985_ = (((_e2912_ * _e2929_) + (_e2910_ * _e2933_)) + _e2920_);
                                                                phi_5986_ = (((_e2916_ * _e2929_) + (_e2914_ * _e2933_)) + _e2922_);
                                                            } else {
                                                                phi_5985_ = _e2920_;
                                                                phi_5986_ = _e2922_;
                                                            }
                                                            let _e2943_ = phi_5985_;
                                                            let _e2945_ = phi_5986_;
                                                            workgroupBarrier();
                                                            if _e2904_ {
                                                            } else {
                                                                phi_19422_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2873_] = _e2945_;
                                                            if _e2907_ {
                                                            } else {
                                                                phi_19422_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2906_] = _e2943_;
                                                            let _e2949_ = (_e2916_ + _e2910_);
                                                            workgroupBarrier();
                                                            phi_5936_ = ((_e2912_ * _e2914_) + (_e2910_ * _e2910_));
                                                            phi_5939_ = (_e2912_ * _e2949_);
                                                            phi_5941_ = (_e2914_ * _e2949_);
                                                            phi_5943_ = ((_e2916_ * _e2916_) + (_e2914_ * _e2912_));
                                                            phi_5945_ = (_e2918_ << bitcast<u32>(1i));
                                                            phi_5947_ = _e2943_;
                                                            phi_5949_ = _e2945_;
                                                        } else {
                                                            phi_5936_ = f32();
                                                            phi_5939_ = f32();
                                                            phi_5941_ = f32();
                                                            phi_5943_ = f32();
                                                            phi_5945_ = u32();
                                                            phi_5947_ = f32();
                                                            phi_5949_ = f32();
                                                        }
                                                        let _e2958_ = phi_5936_;
                                                        let _e2960_ = phi_5939_;
                                                        let _e2962_ = phi_5941_;
                                                        let _e2964_ = phi_5943_;
                                                        let _e2966_ = phi_5945_;
                                                        let _e2968_ = phi_5947_;
                                                        let _e2970_ = phi_5949_;
                                                        phi_5935_ = _e2958_;
                                                        phi_5938_ = _e2960_;
                                                        phi_5940_ = _e2962_;
                                                        phi_5942_ = _e2964_;
                                                        phi_5944_ = _e2966_;
                                                        phi_5946_ = _e2968_;
                                                        phi_5948_ = _e2970_;
                                                        phi_19422_ = _e2357_;
                                                        if !(_e2923_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2973_ = phi_19422_;
                                                    phi_19432_ = _e2973_;
                                                    if _e2973_ {
                                                        break;
                                                    }
                                                    if _e2886_ {
                                                        phi_6035_ = array<f32, 2>(_e2864_, _e2871_);
                                                    } else {
                                                        let _e2975_ = ((_e2873_ - 1u) & 255u);
                                                        if (_e2975_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e2978_ = scan_scratch[_e2975_];
                                                        let _e2979_ = (256u + _e2975_);
                                                        if (_e2979_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e2982_ = scan_scratch[_e2979_];
                                                        phi_6035_ = array<f32, 2>(_e2978_, _e2982_);
                                                    }
                                                    let _e2985_ = phi_6035_;
                                                    if (_e297_ > 0u) {
                                                        if (_e297_ <= 256u) {
                                                            phi_6045_ = (_e297_ - 1u);
                                                        } else {
                                                            phi_6045_ = 255u;
                                                        }
                                                        let _e2990_ = phi_6045_;
                                                        if (_e2990_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2990_) < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6092_ = vec4<f32>(_e2985_[0], _e849_.y, _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6092_ = vec4<f32>(_e849_.x, _e2985_[0], _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6092_ = vec4<f32>(_e849_.x, _e849_.y, _e2985_[0], _e849_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6092_ = vec4<f32>(_e849_.x, _e849_.y, _e849_.z, _e2985_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3017_ = phi_6092_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6104_ = vec4<f32>(_e2985_[1], _e847_.y, _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6104_ = vec4<f32>(_e847_.x, _e2985_[1], _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6104_ = vec4<f32>(_e847_.x, _e847_.y, _e2985_[1], _e847_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6104_ = vec4<f32>(_e847_.x, _e847_.y, _e847_.z, _e2985_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e3041_ = phi_6104_;
                                                    if _e291_ {
                                                        let _e3042_ = (_e1017_ - _e2985_[1]);
                                                        let _e3046_ = bitcast<u32>(((_e2389_ * _e2985_[0]) + (_e2390_ * _e3042_)));
                                                        let _e3047_ = (_e3046_ & 2139095040u);
                                                        if (_e3047_ == 2139095040u) {
                                                            phi_6124_ = true;
                                                        } else {
                                                            phi_6124_ = (_e3047_ == 0u);
                                                        }
                                                        let _e3051_ = phi_6124_;
                                                        let _e3053_ = bitcast<f32>(select(_e3046_, 0u, _e3051_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6140_ = vec4<f32>(_e3053_, _e839_.y, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6140_ = vec4<f32>(_e839_.x, _e3053_, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6140_ = vec4<f32>(_e839_.x, _e839_.y, _e3053_, _e839_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6140_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e3053_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3076_ = phi_6140_;
                                                        let _e3081_ = bitcast<u32>(((_e2985_[1] + (_e2390_ * _e2985_[0])) + (_e2391_ * _e3042_)));
                                                        let _e3082_ = (_e3081_ & 2139095040u);
                                                        if (_e3082_ == 2139095040u) {
                                                            phi_6157_ = true;
                                                        } else {
                                                            phi_6157_ = (_e3082_ == 0u);
                                                        }
                                                        let _e3086_ = phi_6157_;
                                                        let _e3088_ = bitcast<f32>(select(_e3081_, 0u, _e3086_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6173_ = vec4<f32>(_e3088_, _e841_.y, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6173_ = vec4<f32>(_e841_.x, _e3088_, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6173_ = vec4<f32>(_e841_.x, _e841_.y, _e3088_, _e841_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6173_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e3088_);
                                                                break;
                                                            }
                                                        }
                                                        let _e3111_ = phi_6173_;
                                                        phi_6174_ = _e3076_;
                                                        phi_6175_ = _e3111_;
                                                    } else {
                                                        phi_6174_ = _e839_;
                                                        phi_6175_ = _e841_;
                                                    }
                                                    let _e3113_ = phi_6174_;
                                                    let _e3115_ = phi_6175_;
                                                    phi_19435_ = _e2973_;
                                                    phi_6740_ = _e835_;
                                                    phi_6741_ = _e837_;
                                                    phi_6742_ = _e3113_;
                                                    phi_6743_ = _e3115_;
                                                    phi_6744_ = _e843_;
                                                    phi_6745_ = _e845_;
                                                    phi_6746_ = _e3041_;
                                                    phi_6747_ = _e3017_;
                                                } else {
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6186_ = _e810_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6186_ = _e810_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6186_ = _e810_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6186_ = _e810_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2398_ = phi_6186_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6197_ = _e817_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6197_ = _e817_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6197_ = _e817_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6197_ = _e817_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2405_ = phi_6197_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6209_ = _e824_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6209_ = _e824_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6209_ = _e824_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6209_ = _e824_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2413_ = phi_6209_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6220_ = _e831_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6220_ = _e831_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6220_ = _e831_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6220_ = _e831_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2420_ = phi_6220_;
                                                    let _e2422_ = (_e108_ & 255u);
                                                    let _e2423_ = (_e2390_ + _e2390_);
                                                    let _e2424_ = (_e2391_ + _e2391_);
                                                    let _e2426_ = ((_e2389_ + _e2389_) - 1f);
                                                    let _e2427_ = -(_e2423_);
                                                    let _e2428_ = (1f - _e2424_);
                                                    if _e291_ {
                                                        phi_6233_ = (_e2423_ * _e1017_);
                                                    } else {
                                                        phi_6233_ = 0f;
                                                    }
                                                    let _e2431_ = phi_6233_;
                                                    if _e291_ {
                                                        phi_6238_ = (_e2424_ * _e1017_);
                                                    } else {
                                                        phi_6238_ = 0f;
                                                    }
                                                    let _e2434_ = phi_6238_;
                                                    if _e291_ {
                                                        phi_6243_ = (_e2423_ * _e1030_);
                                                    } else {
                                                        phi_6243_ = 0f;
                                                    }
                                                    let _e2437_ = phi_6243_;
                                                    if _e291_ {
                                                        phi_6248_ = (_e2424_ * _e1030_);
                                                    } else {
                                                        phi_6248_ = 0f;
                                                    }
                                                    let _e2440_ = phi_6248_;
                                                    let _e2441_ = (_e2422_ == 0u);
                                                    if _e2441_ {
                                                        if (_e297_ > 0u) {
                                                            phi_6273_ = (_e2440_ + ((_e2423_ * _e2413_) + (_e2428_ * _e2420_)));
                                                            phi_6274_ = (_e2437_ + ((_e2426_ * _e2413_) + (_e2427_ * _e2420_)));
                                                            phi_6275_ = (_e2434_ + ((_e2423_ * _e2398_) + (_e2428_ * _e2405_)));
                                                            phi_6276_ = (_e2431_ + ((_e2426_ * _e2398_) + (_e2427_ * _e2405_)));
                                                        } else {
                                                            phi_6273_ = _e2440_;
                                                            phi_6274_ = _e2437_;
                                                            phi_6275_ = _e2434_;
                                                            phi_6276_ = _e2431_;
                                                        }
                                                        let _e2460_ = phi_6273_;
                                                        let _e2462_ = phi_6274_;
                                                        let _e2464_ = phi_6275_;
                                                        let _e2466_ = phi_6276_;
                                                        phi_6277_ = _e2460_;
                                                        phi_6278_ = _e2462_;
                                                        phi_6279_ = _e2464_;
                                                        phi_6280_ = _e2466_;
                                                    } else {
                                                        phi_6277_ = _e2440_;
                                                        phi_6278_ = _e2437_;
                                                        phi_6279_ = _e2434_;
                                                        phi_6280_ = _e2431_;
                                                    }
                                                    let _e2468_ = phi_6277_;
                                                    let _e2470_ = phi_6278_;
                                                    let _e2472_ = phi_6279_;
                                                    let _e2474_ = phi_6280_;
                                                    let _e2475_ = (_e2422_ < 1024u);
                                                    if _e2475_ {
                                                    } else {
                                                        phi_19432_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2422_] = _e2474_;
                                                    let _e2477_ = (256u + _e2422_);
                                                    let _e2478_ = (_e2477_ < 1024u);
                                                    if _e2478_ {
                                                    } else {
                                                        phi_19432_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2477_] = _e2472_;
                                                    let _e2480_ = (512u + _e2422_);
                                                    let _e2481_ = (_e2480_ < 1024u);
                                                    if _e2481_ {
                                                    } else {
                                                        phi_19432_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2480_] = _e2470_;
                                                    let _e2483_ = (768u + _e2422_);
                                                    let _e2484_ = (_e2483_ < 1024u);
                                                    if _e2484_ {
                                                    } else {
                                                        phi_19432_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e2483_] = _e2468_;
                                                    workgroupBarrier();
                                                    phi_6309_ = _e2428_;
                                                    phi_6312_ = _e2423_;
                                                    phi_6314_ = _e2427_;
                                                    phi_6316_ = _e2426_;
                                                    phi_6318_ = 1u;
                                                    phi_6320_ = _e2468_;
                                                    phi_6322_ = _e2470_;
                                                    phi_6324_ = _e2472_;
                                                    phi_6326_ = _e2474_;
                                                    loop {
                                                        let _e2487_ = phi_6309_;
                                                        let _e2489_ = phi_6312_;
                                                        let _e2491_ = phi_6314_;
                                                        let _e2493_ = phi_6316_;
                                                        let _e2495_ = phi_6318_;
                                                        let _e2497_ = phi_6320_;
                                                        let _e2499_ = phi_6322_;
                                                        let _e2501_ = phi_6324_;
                                                        let _e2503_ = phi_6326_;
                                                        let _e2504_ = (_e2495_ < 256u);
                                                        if _e2504_ {
                                                            if (_e2422_ >= _e2495_) {
                                                                let _e2507_ = ((_e2422_ - _e2495_) & 255u);
                                                                if (_e2507_ < 1024u) {
                                                                } else {
                                                                    phi_19385_ = true;
                                                                    break;
                                                                }
                                                                let _e2510_ = scan_scratch[_e2507_];
                                                                let _e2511_ = (256u + _e2507_);
                                                                if (_e2511_ < 1024u) {
                                                                } else {
                                                                    phi_19385_ = true;
                                                                    break;
                                                                }
                                                                let _e2514_ = scan_scratch[_e2511_];
                                                                let _e2515_ = (512u + _e2507_);
                                                                if (_e2515_ < 1024u) {
                                                                } else {
                                                                    phi_19385_ = true;
                                                                    break;
                                                                }
                                                                let _e2518_ = scan_scratch[_e2515_];
                                                                let _e2519_ = (768u + _e2507_);
                                                                if (_e2519_ < 1024u) {
                                                                } else {
                                                                    phi_19385_ = true;
                                                                    break;
                                                                }
                                                                let _e2522_ = scan_scratch[_e2519_];
                                                                phi_6387_ = (((_e2489_ * _e2518_) + (_e2487_ * _e2522_)) + _e2497_);
                                                                phi_6388_ = (((_e2493_ * _e2518_) + (_e2491_ * _e2522_)) + _e2499_);
                                                                phi_6389_ = (((_e2489_ * _e2510_) + (_e2487_ * _e2514_)) + _e2501_);
                                                                phi_6390_ = (((_e2493_ * _e2510_) + (_e2491_ * _e2514_)) + _e2503_);
                                                            } else {
                                                                phi_6387_ = _e2497_;
                                                                phi_6388_ = _e2499_;
                                                                phi_6389_ = _e2501_;
                                                                phi_6390_ = _e2503_;
                                                            }
                                                            let _e2540_ = phi_6387_;
                                                            let _e2542_ = phi_6388_;
                                                            let _e2544_ = phi_6389_;
                                                            let _e2546_ = phi_6390_;
                                                            workgroupBarrier();
                                                            if _e2475_ {
                                                            } else {
                                                                phi_19385_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2422_] = _e2546_;
                                                            if _e2478_ {
                                                            } else {
                                                                phi_19385_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2477_] = _e2544_;
                                                            if _e2481_ {
                                                            } else {
                                                                phi_19385_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2480_] = _e2542_;
                                                            if _e2484_ {
                                                            } else {
                                                                phi_19385_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2483_] = _e2540_;
                                                            let _e2550_ = (_e2493_ + _e2487_);
                                                            workgroupBarrier();
                                                            phi_6310_ = ((_e2489_ * _e2491_) + (_e2487_ * _e2487_));
                                                            phi_6313_ = (_e2489_ * _e2550_);
                                                            phi_6315_ = (_e2491_ * _e2550_);
                                                            phi_6317_ = ((_e2493_ * _e2493_) + (_e2491_ * _e2489_));
                                                            phi_6319_ = (_e2495_ << bitcast<u32>(1i));
                                                            phi_6321_ = _e2540_;
                                                            phi_6323_ = _e2542_;
                                                            phi_6325_ = _e2544_;
                                                            phi_6327_ = _e2546_;
                                                        } else {
                                                            phi_6310_ = f32();
                                                            phi_6313_ = f32();
                                                            phi_6315_ = f32();
                                                            phi_6317_ = f32();
                                                            phi_6319_ = u32();
                                                            phi_6321_ = f32();
                                                            phi_6323_ = f32();
                                                            phi_6325_ = f32();
                                                            phi_6327_ = f32();
                                                        }
                                                        let _e2559_ = phi_6310_;
                                                        let _e2561_ = phi_6313_;
                                                        let _e2563_ = phi_6315_;
                                                        let _e2565_ = phi_6317_;
                                                        let _e2567_ = phi_6319_;
                                                        let _e2569_ = phi_6321_;
                                                        let _e2571_ = phi_6323_;
                                                        let _e2573_ = phi_6325_;
                                                        let _e2575_ = phi_6327_;
                                                        phi_6309_ = _e2559_;
                                                        phi_6312_ = _e2561_;
                                                        phi_6314_ = _e2563_;
                                                        phi_6316_ = _e2565_;
                                                        phi_6318_ = _e2567_;
                                                        phi_6320_ = _e2569_;
                                                        phi_6322_ = _e2571_;
                                                        phi_6324_ = _e2573_;
                                                        phi_6326_ = _e2575_;
                                                        phi_19385_ = _e2357_;
                                                        if !(_e2504_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2578_ = phi_19385_;
                                                    phi_19432_ = _e2578_;
                                                    if _e2578_ {
                                                        break;
                                                    }
                                                    if _e2441_ {
                                                        phi_6470_ = array<f32, 2>(_e2413_, _e2420_);
                                                        phi_6471_ = array<f32, 2>(_e2398_, _e2405_);
                                                    } else {
                                                        let _e2580_ = ((_e2422_ - 1u) & 255u);
                                                        if (_e2580_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e2583_ = scan_scratch[_e2580_];
                                                        let _e2584_ = (256u + _e2580_);
                                                        if (_e2584_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e2587_ = scan_scratch[_e2584_];
                                                        let _e2589_ = (512u + _e2580_);
                                                        if (_e2589_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e2592_ = scan_scratch[_e2589_];
                                                        let _e2593_ = (768u + _e2580_);
                                                        if (_e2593_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        let _e2596_ = scan_scratch[_e2593_];
                                                        phi_6470_ = array<f32, 2>(_e2592_, _e2596_);
                                                        phi_6471_ = array<f32, 2>(_e2583_, _e2587_);
                                                    }
                                                    let _e2599_ = phi_6470_;
                                                    let _e2601_ = phi_6471_;
                                                    if (_e297_ > 0u) {
                                                        if (_e297_ <= 256u) {
                                                            phi_6481_ = (_e297_ - 1u);
                                                        } else {
                                                            phi_6481_ = 255u;
                                                        }
                                                        let _e2606_ = phi_6481_;
                                                        if (_e2606_ < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        if ((256u + _e2606_) < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        if ((512u + _e2606_) < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                        if ((768u + _e2606_) < 1024u) {
                                                        } else {
                                                            phi_19432_ = true;
                                                            break;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6564_ = vec4<f32>(_e2601_[0], _e849_.y, _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6564_ = vec4<f32>(_e849_.x, _e2601_[0], _e849_.z, _e849_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6564_ = vec4<f32>(_e849_.x, _e849_.y, _e2601_[0], _e849_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6564_ = vec4<f32>(_e849_.x, _e849_.y, _e849_.z, _e2601_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2637_ = phi_6564_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6576_ = vec4<f32>(_e2601_[1], _e847_.y, _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6576_ = vec4<f32>(_e847_.x, _e2601_[1], _e847_.z, _e847_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6576_ = vec4<f32>(_e847_.x, _e847_.y, _e2601_[1], _e847_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6576_ = vec4<f32>(_e847_.x, _e847_.y, _e847_.z, _e2601_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2661_ = phi_6576_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6588_ = vec4<f32>(_e2599_[0], _e845_.y, _e845_.z, _e845_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6588_ = vec4<f32>(_e845_.x, _e2599_[0], _e845_.z, _e845_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6588_ = vec4<f32>(_e845_.x, _e845_.y, _e2599_[0], _e845_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6588_ = vec4<f32>(_e845_.x, _e845_.y, _e845_.z, _e2599_[0]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2685_ = phi_6588_;
                                                    switch bitcast<i32>(_e853_) {
                                                        case 0: {
                                                            phi_6600_ = vec4<f32>(_e2599_[1], _e843_.y, _e843_.z, _e843_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6600_ = vec4<f32>(_e843_.x, _e2599_[1], _e843_.z, _e843_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6600_ = vec4<f32>(_e843_.x, _e843_.y, _e2599_[1], _e843_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6600_ = vec4<f32>(_e843_.x, _e843_.y, _e843_.z, _e2599_[1]);
                                                            break;
                                                        }
                                                    }
                                                    let _e2709_ = phi_6600_;
                                                    if _e291_ {
                                                        let _e2710_ = (_e1017_ - _e2601_[1]);
                                                        let _e2714_ = bitcast<u32>(((_e2389_ * _e2601_[0]) + (_e2390_ * _e2710_)));
                                                        let _e2715_ = (_e2714_ & 2139095040u);
                                                        if (_e2715_ == 2139095040u) {
                                                            phi_6620_ = true;
                                                        } else {
                                                            phi_6620_ = (_e2715_ == 0u);
                                                        }
                                                        let _e2719_ = phi_6620_;
                                                        let _e2721_ = bitcast<f32>(select(_e2714_, 0u, _e2719_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6636_ = vec4<f32>(_e2721_, _e839_.y, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6636_ = vec4<f32>(_e839_.x, _e2721_, _e839_.z, _e839_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6636_ = vec4<f32>(_e839_.x, _e839_.y, _e2721_, _e839_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6636_ = vec4<f32>(_e839_.x, _e839_.y, _e839_.z, _e2721_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2744_ = phi_6636_;
                                                        let _e2749_ = bitcast<u32>(((_e2601_[1] + (_e2390_ * _e2601_[0])) + (_e2391_ * _e2710_)));
                                                        let _e2750_ = (_e2749_ & 2139095040u);
                                                        if (_e2750_ == 2139095040u) {
                                                            phi_6653_ = true;
                                                        } else {
                                                            phi_6653_ = (_e2750_ == 0u);
                                                        }
                                                        let _e2754_ = phi_6653_;
                                                        let _e2756_ = bitcast<f32>(select(_e2749_, 0u, _e2754_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6669_ = vec4<f32>(_e2756_, _e841_.y, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6669_ = vec4<f32>(_e841_.x, _e2756_, _e841_.z, _e841_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6669_ = vec4<f32>(_e841_.x, _e841_.y, _e2756_, _e841_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6669_ = vec4<f32>(_e841_.x, _e841_.y, _e841_.z, _e2756_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2779_ = phi_6669_;
                                                        let _e2780_ = (_e1030_ - _e2599_[1]);
                                                        let _e2784_ = bitcast<u32>(((_e2389_ * _e2599_[0]) + (_e2390_ * _e2780_)));
                                                        let _e2785_ = (_e2784_ & 2139095040u);
                                                        if (_e2785_ == 2139095040u) {
                                                            phi_6686_ = true;
                                                        } else {
                                                            phi_6686_ = (_e2785_ == 0u);
                                                        }
                                                        let _e2789_ = phi_6686_;
                                                        let _e2791_ = bitcast<f32>(select(_e2784_, 0u, _e2789_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6702_ = vec4<f32>(_e2791_, _e835_.y, _e835_.z, _e835_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6702_ = vec4<f32>(_e835_.x, _e2791_, _e835_.z, _e835_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6702_ = vec4<f32>(_e835_.x, _e835_.y, _e2791_, _e835_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6702_ = vec4<f32>(_e835_.x, _e835_.y, _e835_.z, _e2791_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2814_ = phi_6702_;
                                                        let _e2819_ = bitcast<u32>(((_e2599_[1] + (_e2390_ * _e2599_[0])) + (_e2391_ * _e2780_)));
                                                        let _e2820_ = (_e2819_ & 2139095040u);
                                                        if (_e2820_ == 2139095040u) {
                                                            phi_6719_ = true;
                                                        } else {
                                                            phi_6719_ = (_e2820_ == 0u);
                                                        }
                                                        let _e2824_ = phi_6719_;
                                                        let _e2826_ = bitcast<f32>(select(_e2819_, 0u, _e2824_));
                                                        switch bitcast<i32>(_e853_) {
                                                            case 0: {
                                                                phi_6735_ = vec4<f32>(_e2826_, _e837_.y, _e837_.z, _e837_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_6735_ = vec4<f32>(_e837_.x, _e2826_, _e837_.z, _e837_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_6735_ = vec4<f32>(_e837_.x, _e837_.y, _e2826_, _e837_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_6735_ = vec4<f32>(_e837_.x, _e837_.y, _e837_.z, _e2826_);
                                                                break;
                                                            }
                                                        }
                                                        let _e2849_ = phi_6735_;
                                                        phi_6736_ = _e2814_;
                                                        phi_6737_ = _e2849_;
                                                        phi_6738_ = _e2744_;
                                                        phi_6739_ = _e2779_;
                                                    } else {
                                                        phi_6736_ = _e835_;
                                                        phi_6737_ = _e837_;
                                                        phi_6738_ = _e839_;
                                                        phi_6739_ = _e841_;
                                                    }
                                                    let _e2851_ = phi_6736_;
                                                    let _e2853_ = phi_6737_;
                                                    let _e2855_ = phi_6738_;
                                                    let _e2857_ = phi_6739_;
                                                    phi_19435_ = _e2578_;
                                                    phi_6740_ = _e2851_;
                                                    phi_6741_ = _e2853_;
                                                    phi_6742_ = _e2855_;
                                                    phi_6743_ = _e2857_;
                                                    phi_6744_ = _e2709_;
                                                    phi_6745_ = _e2685_;
                                                    phi_6746_ = _e2661_;
                                                    phi_6747_ = _e2637_;
                                                }
                                                let _e3117_ = phi_19435_;
                                                let _e3119_ = phi_6740_;
                                                let _e3121_ = phi_6741_;
                                                let _e3123_ = phi_6742_;
                                                let _e3125_ = phi_6743_;
                                                let _e3127_ = phi_6744_;
                                                let _e3129_ = phi_6745_;
                                                let _e3131_ = phi_6746_;
                                                let _e3133_ = phi_6747_;
                                                phi_19434_ = _e3117_;
                                                phi_6748_ = _e3119_;
                                                phi_6749_ = _e3121_;
                                                phi_6750_ = _e3123_;
                                                phi_6751_ = _e3125_;
                                                phi_6752_ = _e3127_;
                                                phi_6753_ = _e3129_;
                                                phi_6754_ = _e3131_;
                                                phi_6755_ = _e3133_;
                                            } else {
                                                phi_19434_ = _e2357_;
                                                phi_6748_ = _e2359_;
                                                phi_6749_ = _e2361_;
                                                phi_6750_ = _e2363_;
                                                phi_6751_ = _e2365_;
                                                phi_6752_ = _e2367_;
                                                phi_6753_ = _e2369_;
                                                phi_6754_ = _e2371_;
                                                phi_6755_ = _e2373_;
                                            }
                                            let _e3135_ = phi_19434_;
                                            let _e3137_ = phi_6748_;
                                            let _e3139_ = phi_6749_;
                                            let _e3141_ = phi_6750_;
                                            let _e3143_ = phi_6751_;
                                            let _e3145_ = phi_6752_;
                                            let _e3147_ = phi_6753_;
                                            let _e3149_ = phi_6754_;
                                            let _e3151_ = phi_6755_;
                                            phi_19433_ = _e3135_;
                                            phi_2427_ = _e3137_;
                                            phi_2430_ = _e3139_;
                                            phi_2432_ = _e3141_;
                                            phi_2434_ = _e3143_;
                                            phi_2436_ = _e3145_;
                                            phi_2438_ = _e3147_;
                                            phi_2440_ = _e3149_;
                                            phi_2442_ = _e3151_;
                                            phi_2444_ = (_e851_ + 1u);
                                        } else {
                                            phi_19433_ = _e833_;
                                            phi_2427_ = vec4<f32>();
                                            phi_2430_ = vec4<f32>();
                                            phi_2432_ = vec4<f32>();
                                            phi_2434_ = vec4<f32>();
                                            phi_2436_ = vec4<f32>();
                                            phi_2438_ = vec4<f32>();
                                            phi_2440_ = vec4<f32>();
                                            phi_2442_ = vec4<f32>();
                                            phi_2444_ = u32();
                                        }
                                        let _e3154_ = phi_19433_;
                                        let _e3156_ = phi_2427_;
                                        let _e3158_ = phi_2430_;
                                        let _e3160_ = phi_2432_;
                                        let _e3162_ = phi_2434_;
                                        let _e3164_ = phi_2436_;
                                        let _e3166_ = phi_2438_;
                                        let _e3168_ = phi_2440_;
                                        let _e3170_ = phi_2442_;
                                        let _e3172_ = phi_2444_;
                                        phi_19053_ = _e3154_;
                                        phi_2426_ = _e3156_;
                                        phi_2429_ = _e3158_;
                                        phi_2431_ = _e3160_;
                                        phi_2433_ = _e3162_;
                                        phi_2435_ = _e3164_;
                                        phi_2437_ = _e3166_;
                                        phi_2439_ = _e3168_;
                                        phi_2441_ = _e3170_;
                                        phi_2443_ = _e3172_;
                                        phi_19432_ = _e3154_;
                                        if !(_e852_) {
                                            break;
                                        }
                                    }
                                    let _e3175_ = phi_19432_;
                                    if _e3175_ {
                                        break;
                                    }
                                    if _e291_ {
                                        if (_e285_ == 2u) {
                                            let _e4055_ = (_e299_ * select(6u, 3u, _e134_));
                                            let _e4056_ = (_e4055_ < _e100_);
                                            if _e4056_ {
                                                if _e4056_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4059_ = upstream_adjs.member[_e4055_];
                                                phi_6777_ = _e4059_;
                                            } else {
                                                phi_6777_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4061_ = phi_6777_;
                                            let _e4062_ = (_e4055_ + 1u);
                                            let _e4063_ = (_e4062_ < _e100_);
                                            if _e4063_ {
                                                if _e4063_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4066_ = upstream_adjs.member[_e4062_];
                                                phi_6790_ = _e4066_;
                                            } else {
                                                phi_6790_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4068_ = phi_6790_;
                                            let _e4069_ = (_e4055_ + 2u);
                                            let _e4070_ = (_e4069_ < _e100_);
                                            if _e4070_ {
                                                if _e4070_ {
                                                } else {
                                                    break;
                                                }
                                                let _e4073_ = upstream_adjs.member[_e4069_];
                                                phi_6803_ = _e4073_;
                                            } else {
                                                phi_6803_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4075_ = phi_6803_;
                                            if _e134_ {
                                                phi_6846_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_6847_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_6848_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e4076_ = (_e4055_ + 3u);
                                                let _e4077_ = (_e4076_ < _e100_);
                                                if _e4077_ {
                                                    if _e4077_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4080_ = upstream_adjs.member[_e4076_];
                                                    phi_6819_ = _e4080_;
                                                } else {
                                                    phi_6819_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4082_ = phi_6819_;
                                                let _e4083_ = (_e4055_ + 4u);
                                                let _e4084_ = (_e4083_ < _e100_);
                                                if _e4084_ {
                                                    if _e4084_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4087_ = upstream_adjs.member[_e4083_];
                                                    phi_6832_ = _e4087_;
                                                } else {
                                                    phi_6832_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4089_ = phi_6832_;
                                                let _e4090_ = (_e4055_ + 5u);
                                                let _e4091_ = (_e4090_ < _e100_);
                                                if _e4091_ {
                                                    if _e4091_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4094_ = upstream_adjs.member[_e4090_];
                                                    phi_6845_ = _e4094_;
                                                } else {
                                                    phi_6845_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4096_ = phi_6845_;
                                                phi_6846_ = _e4089_;
                                                phi_6847_ = _e4082_;
                                                phi_6848_ = _e4096_;
                                            }
                                            let _e4098_ = phi_6846_;
                                            let _e4100_ = phi_6847_;
                                            let _e4102_ = phi_6848_;
                                            phi_8234_ = _e4098_;
                                            phi_8235_ = _e4100_;
                                            phi_8236_ = _e4068_;
                                            phi_8237_ = _e4061_;
                                            phi_8238_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8239_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8240_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8241_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8242_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8243_ = 0f;
                                            phi_8244_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            phi_8245_ = _e4102_;
                                            phi_8246_ = _e4075_;
                                        } else {
                                            let _e3177_ = (_e299_ * _e286_);
                                            let _e3178_ = (_e3177_ < _e100_);
                                            if _e3178_ {
                                                if _e3178_ {
                                                } else {
                                                    break;
                                                }
                                                let _e3181_ = upstream_adjs.member[_e3177_];
                                                phi_6861_ = _e3181_;
                                            } else {
                                                phi_6861_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e3183_ = phi_6861_;
                                            if _e134_ {
                                                phi_6878_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3184_ = (_e3177_ + 1u);
                                                let _e3185_ = (_e3184_ < _e100_);
                                                if _e3185_ {
                                                    if _e3185_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e3188_ = upstream_adjs.member[_e3184_];
                                                    phi_6877_ = _e3188_;
                                                } else {
                                                    phi_6877_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e3190_ = phi_6877_;
                                                phi_6878_ = _e3190_;
                                            }
                                            let _e3192_ = phi_6878_;
                                            let _e3207_ = local;
                                            let _e3212_ = local_1_;
                                            let _e3217_ = local_2_;
                                            let _e3222_ = local_3_;
                                            let _e3231_ = local_4_;
                                            let _e3236_ = local_5_;
                                            let _e3241_ = local_6_;
                                            let _e3246_ = local_7_;
                                            let _e3253_ = bitcast<u32>((((_e200_.x * _e723_.x) + (_e186_.x * _e3207_.x)) + (_e193_.x * _e3231_.x)));
                                            let _e3254_ = (_e3253_ & 2139095040u);
                                            if (_e3254_ == 2139095040u) {
                                                phi_6933_ = true;
                                            } else {
                                                phi_6933_ = (_e3254_ == 0u);
                                            }
                                            let _e3258_ = phi_6933_;
                                            let _e3261_ = bitcast<u32>((((_e200_.y * _e723_.y) + (_e186_.y * _e3212_.y)) + (_e193_.y * _e3236_.y)));
                                            let _e3262_ = (_e3261_ & 2139095040u);
                                            if (_e3262_ == 2139095040u) {
                                                phi_6949_ = true;
                                            } else {
                                                phi_6949_ = (_e3262_ == 0u);
                                            }
                                            let _e3266_ = phi_6949_;
                                            let _e3269_ = bitcast<u32>((((_e200_.z * _e723_.z) + (_e186_.z * _e3217_.z)) + (_e193_.z * _e3241_.z)));
                                            let _e3270_ = (_e3269_ & 2139095040u);
                                            if (_e3270_ == 2139095040u) {
                                                phi_6965_ = true;
                                            } else {
                                                phi_6965_ = (_e3270_ == 0u);
                                            }
                                            let _e3274_ = phi_6965_;
                                            let _e3277_ = bitcast<u32>((((_e200_.w * _e723_.w) + (_e186_.w * _e3222_.w)) + (_e193_.w * _e3246_.w)));
                                            let _e3278_ = (_e3277_ & 2139095040u);
                                            if (_e3278_ == 2139095040u) {
                                                phi_6981_ = true;
                                            } else {
                                                phi_6981_ = (_e3278_ == 0u);
                                            }
                                            let _e3282_ = phi_6981_;
                                            if _e134_ {
                                                phi_7099_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                let _e3294_ = local_8_;
                                                let _e3298_ = local_9_;
                                                let _e3302_ = local_10_;
                                                let _e3306_ = local_11_;
                                                let _e3314_ = local_12_;
                                                let _e3318_ = local_13_;
                                                let _e3322_ = local_14_;
                                                let _e3326_ = local_15_;
                                                let _e3333_ = bitcast<u32>((((_e200_.x * _e721_.x) + (_e186_.x * _e3294_.x)) + (_e193_.x * _e3314_.x)));
                                                let _e3334_ = (_e3333_ & 2139095040u);
                                                if (_e3334_ == 2139095040u) {
                                                    phi_7044_ = true;
                                                } else {
                                                    phi_7044_ = (_e3334_ == 0u);
                                                }
                                                let _e3338_ = phi_7044_;
                                                let _e3341_ = bitcast<u32>((((_e200_.y * _e721_.y) + (_e186_.y * _e3298_.y)) + (_e193_.y * _e3318_.y)));
                                                let _e3342_ = (_e3341_ & 2139095040u);
                                                if (_e3342_ == 2139095040u) {
                                                    phi_7060_ = true;
                                                } else {
                                                    phi_7060_ = (_e3342_ == 0u);
                                                }
                                                let _e3346_ = phi_7060_;
                                                let _e3349_ = bitcast<u32>((((_e200_.z * _e721_.z) + (_e186_.z * _e3302_.z)) + (_e193_.z * _e3322_.z)));
                                                let _e3350_ = (_e3349_ & 2139095040u);
                                                if (_e3350_ == 2139095040u) {
                                                    phi_7076_ = true;
                                                } else {
                                                    phi_7076_ = (_e3350_ == 0u);
                                                }
                                                let _e3354_ = phi_7076_;
                                                let _e3357_ = bitcast<u32>((((_e200_.w * _e721_.w) + (_e186_.w * _e3306_.w)) + (_e193_.w * _e3326_.w)));
                                                let _e3358_ = (_e3357_ & 2139095040u);
                                                if (_e3358_ == 2139095040u) {
                                                    phi_7092_ = true;
                                                } else {
                                                    phi_7092_ = (_e3358_ == 0u);
                                                }
                                                let _e3362_ = phi_7092_;
                                                phi_7099_ = vec4<f32>(bitcast<f32>(select(_e3333_, 0u, _e3338_)), bitcast<f32>(select(_e3341_, 0u, _e3346_)), bitcast<f32>(select(_e3349_, 0u, _e3354_)), bitcast<f32>(select(_e3357_, 0u, _e3362_)));
                                            }
                                            let _e3367_ = phi_7099_;
                                            let _e3368_ = bitcast<u32>(bitcast<f32>(select(_e3253_, 0u, _e3258_)));
                                            let _e3369_ = (_e3368_ & 2139095040u);
                                            if (_e3369_ == 2139095040u) {
                                                phi_7110_ = true;
                                            } else {
                                                phi_7110_ = (_e3369_ == 0u);
                                            }
                                            let _e3373_ = phi_7110_;
                                            let _e3375_ = bitcast<f32>(select(_e3368_, 0u, _e3373_));
                                            let _e3376_ = bitcast<u32>(bitcast<f32>(select(_e3261_, 0u, _e3266_)));
                                            let _e3377_ = (_e3376_ & 2139095040u);
                                            if (_e3377_ == 2139095040u) {
                                                phi_7126_ = true;
                                            } else {
                                                phi_7126_ = (_e3377_ == 0u);
                                            }
                                            let _e3381_ = phi_7126_;
                                            let _e3383_ = bitcast<f32>(select(_e3376_, 0u, _e3381_));
                                            let _e3384_ = bitcast<u32>(bitcast<f32>(select(_e3269_, 0u, _e3274_)));
                                            let _e3385_ = (_e3384_ & 2139095040u);
                                            if (_e3385_ == 2139095040u) {
                                                phi_7142_ = true;
                                            } else {
                                                phi_7142_ = (_e3385_ == 0u);
                                            }
                                            let _e3389_ = phi_7142_;
                                            let _e3391_ = bitcast<f32>(select(_e3384_, 0u, _e3389_));
                                            let _e3392_ = bitcast<u32>(bitcast<f32>(select(_e3277_, 0u, _e3282_)));
                                            let _e3393_ = (_e3392_ & 2139095040u);
                                            if (_e3393_ == 2139095040u) {
                                                phi_7158_ = true;
                                            } else {
                                                phi_7158_ = (_e3393_ == 0u);
                                            }
                                            let _e3397_ = phi_7158_;
                                            let _e3399_ = bitcast<f32>(select(_e3392_, 0u, _e3397_));
                                            if _e134_ {
                                                phi_8006_ = type_23_(array<vec4<f32>, 4>((_e3183_ * _e3375_), (_e3183_ * _e3383_), (_e3183_ * _e3391_), (_e3183_ * _e3399_)), vec4<f32>(((((_e3183_.x * _e207_.x) + (_e3183_.y * _e207_.y)) + (_e3183_.z * _e207_.z)) + (_e3183_.w * _e207_.w)), ((((_e3183_.x * _e214_.x) + (_e3183_.y * _e214_.y)) + (_e3183_.z * _e214_.z)) + (_e3183_.w * _e214_.w)), ((((_e3183_.x * _e221_.x) + (_e3183_.y * _e221_.y)) + (_e3183_.z * _e221_.z)) + (_e3183_.w * _e221_.w)), ((((_e3183_.x * _e228_.x) + (_e3183_.y * _e228_.y)) + (_e3183_.z * _e228_.z)) + (_e3183_.w * _e228_.w))), vec4<f32>(0f, 0f, 0f, 0f), 0f);
                                            } else {
                                                let _e3401_ = bitcast<u32>(_e3367_.x);
                                                let _e3402_ = (_e3401_ & 2139095040u);
                                                if (_e3402_ == 2139095040u) {
                                                    phi_7245_ = true;
                                                } else {
                                                    phi_7245_ = (_e3402_ == 0u);
                                                }
                                                let _e3406_ = phi_7245_;
                                                let _e3408_ = bitcast<f32>(select(_e3401_, 0u, _e3406_));
                                                let _e3410_ = bitcast<u32>(_e3367_.y);
                                                let _e3411_ = (_e3410_ & 2139095040u);
                                                if (_e3411_ == 2139095040u) {
                                                    phi_7262_ = true;
                                                } else {
                                                    phi_7262_ = (_e3411_ == 0u);
                                                }
                                                let _e3415_ = phi_7262_;
                                                let _e3417_ = bitcast<f32>(select(_e3410_, 0u, _e3415_));
                                                let _e3419_ = bitcast<u32>(_e3367_.z);
                                                let _e3420_ = (_e3419_ & 2139095040u);
                                                if (_e3420_ == 2139095040u) {
                                                    phi_7279_ = true;
                                                } else {
                                                    phi_7279_ = (_e3420_ == 0u);
                                                }
                                                let _e3424_ = phi_7279_;
                                                let _e3426_ = bitcast<f32>(select(_e3419_, 0u, _e3424_));
                                                let _e3428_ = bitcast<u32>(_e3367_.w);
                                                let _e3429_ = (_e3428_ & 2139095040u);
                                                if (_e3429_ == 2139095040u) {
                                                    phi_7296_ = true;
                                                } else {
                                                    phi_7296_ = (_e3429_ == 0u);
                                                }
                                                let _e3433_ = phi_7296_;
                                                let _e3435_ = bitcast<f32>(select(_e3428_, 0u, _e3433_));
                                                let _e3436_ = bitcast<u32>(_e3375_);
                                                let _e3437_ = (_e3436_ & 2139095040u);
                                                if (_e3437_ == 2139095040u) {
                                                    phi_7312_ = true;
                                                } else {
                                                    phi_7312_ = (_e3437_ == 0u);
                                                }
                                                let _e3441_ = phi_7312_;
                                                let _e3443_ = bitcast<f32>(select(_e3436_, 0u, _e3441_));
                                                let _e3444_ = bitcast<u32>(_e3383_);
                                                let _e3445_ = (_e3444_ & 2139095040u);
                                                if (_e3445_ == 2139095040u) {
                                                    phi_7328_ = true;
                                                } else {
                                                    phi_7328_ = (_e3445_ == 0u);
                                                }
                                                let _e3449_ = phi_7328_;
                                                let _e3451_ = bitcast<f32>(select(_e3444_, 0u, _e3449_));
                                                let _e3452_ = bitcast<u32>(_e3391_);
                                                let _e3453_ = (_e3452_ & 2139095040u);
                                                if (_e3453_ == 2139095040u) {
                                                    phi_7344_ = true;
                                                } else {
                                                    phi_7344_ = (_e3453_ == 0u);
                                                }
                                                let _e3457_ = phi_7344_;
                                                let _e3459_ = bitcast<f32>(select(_e3452_, 0u, _e3457_));
                                                let _e3460_ = bitcast<u32>(_e3399_);
                                                let _e3461_ = (_e3460_ & 2139095040u);
                                                if (_e3461_ == 2139095040u) {
                                                    phi_7360_ = true;
                                                } else {
                                                    phi_7360_ = (_e3461_ == 0u);
                                                }
                                                let _e3465_ = phi_7360_;
                                                let _e3467_ = bitcast<f32>(select(_e3460_, 0u, _e3465_));
                                                let _e3512_ = bitcast<u32>((((_e207_.x * _e3443_) + (_e214_.x * _e3451_)) + ((_e221_.x * _e3459_) + (_e228_.x * _e3467_))));
                                                let _e3513_ = (_e3512_ & 2139095040u);
                                                if (_e3513_ == 2139095040u) {
                                                    phi_7420_ = true;
                                                } else {
                                                    phi_7420_ = (_e3513_ == 0u);
                                                }
                                                let _e3517_ = phi_7420_;
                                                let _e3519_ = bitcast<f32>(select(_e3512_, 0u, _e3517_));
                                                let _e3520_ = bitcast<u32>((((_e207_.y * _e3443_) + (_e214_.y * _e3451_)) + ((_e221_.y * _e3459_) + (_e228_.y * _e3467_))));
                                                let _e3521_ = (_e3520_ & 2139095040u);
                                                if (_e3521_ == 2139095040u) {
                                                    phi_7436_ = true;
                                                } else {
                                                    phi_7436_ = (_e3521_ == 0u);
                                                }
                                                let _e3525_ = phi_7436_;
                                                let _e3527_ = bitcast<f32>(select(_e3520_, 0u, _e3525_));
                                                let _e3528_ = bitcast<u32>((((_e207_.z * _e3443_) + (_e214_.z * _e3451_)) + ((_e221_.z * _e3459_) + (_e228_.z * _e3467_))));
                                                let _e3529_ = (_e3528_ & 2139095040u);
                                                if (_e3529_ == 2139095040u) {
                                                    phi_7452_ = true;
                                                } else {
                                                    phi_7452_ = (_e3529_ == 0u);
                                                }
                                                let _e3533_ = phi_7452_;
                                                let _e3535_ = bitcast<f32>(select(_e3528_, 0u, _e3533_));
                                                let _e3536_ = bitcast<u32>((((_e207_.w * _e3443_) + (_e214_.w * _e3451_)) + ((_e221_.w * _e3459_) + (_e228_.w * _e3467_))));
                                                let _e3537_ = (_e3536_ & 2139095040u);
                                                if (_e3537_ == 2139095040u) {
                                                    phi_7468_ = true;
                                                } else {
                                                    phi_7468_ = (_e3537_ == 0u);
                                                }
                                                let _e3541_ = phi_7468_;
                                                let _e3543_ = bitcast<f32>(select(_e3536_, 0u, _e3541_));
                                                let _e3544_ = bitcast<u32>(_e3408_);
                                                let _e3545_ = (_e3544_ & 2139095040u);
                                                if (_e3545_ == 2139095040u) {
                                                    phi_7484_ = true;
                                                } else {
                                                    phi_7484_ = (_e3545_ == 0u);
                                                }
                                                let _e3549_ = phi_7484_;
                                                let _e3551_ = bitcast<f32>(select(_e3544_, 0u, _e3549_));
                                                let _e3552_ = bitcast<u32>(_e3417_);
                                                let _e3553_ = (_e3552_ & 2139095040u);
                                                if (_e3553_ == 2139095040u) {
                                                    phi_7500_ = true;
                                                } else {
                                                    phi_7500_ = (_e3553_ == 0u);
                                                }
                                                let _e3557_ = phi_7500_;
                                                let _e3559_ = bitcast<f32>(select(_e3552_, 0u, _e3557_));
                                                let _e3560_ = bitcast<u32>(_e3426_);
                                                let _e3561_ = (_e3560_ & 2139095040u);
                                                if (_e3561_ == 2139095040u) {
                                                    phi_7516_ = true;
                                                } else {
                                                    phi_7516_ = (_e3561_ == 0u);
                                                }
                                                let _e3565_ = phi_7516_;
                                                let _e3567_ = bitcast<f32>(select(_e3560_, 0u, _e3565_));
                                                let _e3568_ = bitcast<u32>(_e3435_);
                                                let _e3569_ = (_e3568_ & 2139095040u);
                                                if (_e3569_ == 2139095040u) {
                                                    phi_7532_ = true;
                                                } else {
                                                    phi_7532_ = (_e3569_ == 0u);
                                                }
                                                let _e3573_ = phi_7532_;
                                                let _e3575_ = bitcast<f32>(select(_e3568_, 0u, _e3573_));
                                                let _e3604_ = bitcast<u32>((((_e207_.x * _e3551_) + (_e214_.x * _e3559_)) + ((_e221_.x * _e3567_) + (_e228_.x * _e3575_))));
                                                let _e3605_ = (_e3604_ & 2139095040u);
                                                if (_e3605_ == 2139095040u) {
                                                    phi_7592_ = true;
                                                } else {
                                                    phi_7592_ = (_e3605_ == 0u);
                                                }
                                                let _e3609_ = phi_7592_;
                                                let _e3611_ = bitcast<f32>(select(_e3604_, 0u, _e3609_));
                                                let _e3612_ = bitcast<u32>((((_e207_.y * _e3551_) + (_e214_.y * _e3559_)) + ((_e221_.y * _e3567_) + (_e228_.y * _e3575_))));
                                                let _e3613_ = (_e3612_ & 2139095040u);
                                                if (_e3613_ == 2139095040u) {
                                                    phi_7608_ = true;
                                                } else {
                                                    phi_7608_ = (_e3613_ == 0u);
                                                }
                                                let _e3617_ = phi_7608_;
                                                let _e3619_ = bitcast<f32>(select(_e3612_, 0u, _e3617_));
                                                let _e3620_ = bitcast<u32>((((_e207_.z * _e3551_) + (_e214_.z * _e3559_)) + ((_e221_.z * _e3567_) + (_e228_.z * _e3575_))));
                                                let _e3621_ = (_e3620_ & 2139095040u);
                                                if (_e3621_ == 2139095040u) {
                                                    phi_7624_ = true;
                                                } else {
                                                    phi_7624_ = (_e3621_ == 0u);
                                                }
                                                let _e3625_ = phi_7624_;
                                                let _e3627_ = bitcast<f32>(select(_e3620_, 0u, _e3625_));
                                                let _e3628_ = bitcast<u32>((((_e207_.w * _e3551_) + (_e214_.w * _e3559_)) + ((_e221_.w * _e3567_) + (_e228_.w * _e3575_))));
                                                let _e3629_ = (_e3628_ & 2139095040u);
                                                if (_e3629_ == 2139095040u) {
                                                    phi_7640_ = true;
                                                } else {
                                                    phi_7640_ = (_e3629_ == 0u);
                                                }
                                                let _e3633_ = phi_7640_;
                                                let _e3635_ = bitcast<f32>(select(_e3628_, 0u, _e3633_));
                                                if (_e235_.x >= 0f) {
                                                    phi_7651_ = (_e235_.x <= 2f);
                                                } else {
                                                    phi_7651_ = false;
                                                }
                                                let _e3639_ = phi_7651_;
                                                let _e3640_ = bitcast<u32>(_e235_.x);
                                                let _e3641_ = (_e3640_ & 2139095040u);
                                                let _e3642_ = (_e3641_ == 2139095040u);
                                                if _e3642_ {
                                                    if ((_e3640_ & 2147483647u) > 2139095040u) {
                                                        phi_7717_ = 0f;
                                                    } else {
                                                        if ((_e3640_ & 2147483648u) == 0u) {
                                                            phi_7716_ = 2f;
                                                        } else {
                                                            phi_7716_ = 0f;
                                                        }
                                                        let _e3659_ = phi_7716_;
                                                        phi_7717_ = _e3659_;
                                                    }
                                                    let _e3661_ = phi_7717_;
                                                    phi_7776_ = _e3661_;
                                                } else {
                                                    if (_e235_.x < 0f) {
                                                        phi_7775_ = 0f;
                                                    } else {
                                                        if (_e235_.x > 2f) {
                                                            phi_7774_ = 2f;
                                                        } else {
                                                            if _e3642_ {
                                                                phi_7768_ = true;
                                                            } else {
                                                                phi_7768_ = (_e3641_ == 0u);
                                                            }
                                                            let _e3647_ = phi_7768_;
                                                            phi_7774_ = bitcast<f32>(select(_e3640_, 0u, _e3647_));
                                                        }
                                                        let _e3651_ = phi_7774_;
                                                        phi_7775_ = _e3651_;
                                                    }
                                                    let _e3653_ = phi_7775_;
                                                    phi_7776_ = _e3653_;
                                                }
                                                let _e3663_ = phi_7776_;
                                                let _e3668_ = ((_e3519_ + _e3611_) * 0.5f);
                                                let _e3669_ = ((_e3527_ + _e3619_) * 0.5f);
                                                let _e3670_ = ((_e3535_ + _e3627_) * 0.5f);
                                                let _e3671_ = ((_e3543_ + _e3635_) * 0.5f);
                                                if _e3639_ {
                                                    phi_7819_ = (((((_e3183_.x * (_e3668_ - _e3519_)) + (_e3183_.y * (_e3669_ - _e3527_))) + (_e3183_.z * (_e3670_ - _e3535_))) + (_e3183_.w * (_e3671_ - _e3543_))) + ((((_e3192_.x * (_e3668_ - _e3611_)) + (_e3192_.y * (_e3669_ - _e3619_))) + (_e3192_.z * (_e3670_ - _e3627_))) + (_e3192_.w * (_e3671_ - _e3635_))));
                                                } else {
                                                    phi_7819_ = 0f;
                                                }
                                                let _e3704_ = phi_7819_;
                                                let _e3705_ = (0.5f * _e3663_);
                                                let _e3706_ = (1f - _e3705_);
                                                let _e3723_ = ((_e3183_.x * _e3706_) + (_e3192_.x * _e3705_));
                                                let _e3724_ = ((_e3183_.y * _e3706_) + (_e3192_.y * _e3705_));
                                                let _e3725_ = ((_e3183_.z * _e3706_) + (_e3192_.z * _e3705_));
                                                let _e3726_ = ((_e3183_.w * _e3706_) + (_e3192_.w * _e3705_));
                                                let _e3735_ = ((_e3192_.x * _e3706_) + (_e3183_.x * _e3705_));
                                                let _e3736_ = ((_e3192_.y * _e3706_) + (_e3183_.y * _e3705_));
                                                let _e3737_ = ((_e3192_.z * _e3706_) + (_e3183_.z * _e3705_));
                                                let _e3738_ = ((_e3192_.w * _e3706_) + (_e3183_.w * _e3705_));
                                                phi_8006_ = type_23_(array<vec4<f32>, 4>(vec4<f32>(((_e3723_ * _e3375_) + (_e3735_ * _e3408_)), ((_e3724_ * _e3375_) + (_e3736_ * _e3408_)), ((_e3725_ * _e3375_) + (_e3737_ * _e3408_)), ((_e3726_ * _e3375_) + (_e3738_ * _e3408_))), vec4<f32>(((_e3723_ * _e3383_) + (_e3735_ * _e3417_)), ((_e3724_ * _e3383_) + (_e3736_ * _e3417_)), ((_e3725_ * _e3383_) + (_e3737_ * _e3417_)), ((_e3726_ * _e3383_) + (_e3738_ * _e3417_))), vec4<f32>(((_e3723_ * _e3391_) + (_e3735_ * _e3426_)), ((_e3724_ * _e3391_) + (_e3736_ * _e3426_)), ((_e3725_ * _e3391_) + (_e3737_ * _e3426_)), ((_e3726_ * _e3391_) + (_e3738_ * _e3426_))), vec4<f32>(((_e3723_ * _e3399_) + (_e3735_ * _e3435_)), ((_e3724_ * _e3399_) + (_e3736_ * _e3435_)), ((_e3725_ * _e3399_) + (_e3737_ * _e3435_)), ((_e3726_ * _e3399_) + (_e3738_ * _e3435_)))), vec4<f32>(((((_e3723_ * _e207_.x) + (_e3724_ * _e207_.y)) + (_e3725_ * _e207_.z)) + (_e3726_ * _e207_.w)), ((((_e3723_ * _e214_.x) + (_e3724_ * _e214_.y)) + (_e3725_ * _e214_.z)) + (_e3726_ * _e214_.w)), ((((_e3723_ * _e221_.x) + (_e3724_ * _e221_.y)) + (_e3725_ * _e221_.z)) + (_e3726_ * _e221_.w)), ((((_e3723_ * _e228_.x) + (_e3724_ * _e228_.y)) + (_e3725_ * _e228_.z)) + (_e3726_ * _e228_.w))), vec4<f32>(((((_e3735_ * _e207_.x) + (_e3736_ * _e207_.y)) + (_e3737_ * _e207_.z)) + (_e3738_ * _e207_.w)), ((((_e3735_ * _e214_.x) + (_e3736_ * _e214_.y)) + (_e3737_ * _e214_.z)) + (_e3738_ * _e214_.w)), ((((_e3735_ * _e221_.x) + (_e3736_ * _e221_.y)) + (_e3737_ * _e221_.z)) + (_e3738_ * _e221_.w)), ((((_e3735_ * _e228_.x) + (_e3736_ * _e228_.y)) + (_e3737_ * _e228_.z)) + (_e3738_ * _e228_.w))), _e3704_);
                                            }
                                            let _e3907_ = phi_8006_;
                                            let _e3922_ = local_16_;
                                            let _e3927_ = local_17_;
                                            let _e3932_ = local_18_;
                                            let _e3937_ = local_19_;
                                            let _e3950_ = local_20_;
                                            let _e3954_ = local_21_;
                                            let _e3958_ = local_22_;
                                            let _e3962_ = local_23_;
                                            if _e134_ {
                                                phi_8131_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8132_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_8133_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            } else {
                                                phi_8131_ = (_e3907_.member_2_ * _e193_);
                                                phi_8132_ = (_e3907_.member_2_ * _e186_);
                                                phi_8133_ = (_e3907_.member_2_ * _e200_);
                                            }
                                            let _e4002_ = phi_8131_;
                                            let _e4004_ = phi_8132_;
                                            let _e4006_ = phi_8133_;
                                            if ((_e132_ & 2u) != 0u) {
                                                let _e4009_ = ((_e300_ * _e286_) + (_e299_ * _e287_));
                                                let _e4010_ = (_e4009_ < _e100_);
                                                if _e4010_ {
                                                    if _e4010_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4013_ = upstream_adjs.member[_e4009_];
                                                    phi_8151_ = _e4013_;
                                                } else {
                                                    phi_8151_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4015_ = phi_8151_;
                                                let _e4018_ = (_e4009_ + 1u);
                                                let _e4019_ = (_e4018_ < _e100_);
                                                if _e4019_ {
                                                    if _e4019_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e4022_ = upstream_adjs.member[_e4018_];
                                                    phi_8166_ = _e4022_;
                                                } else {
                                                    phi_8166_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4024_ = phi_8166_;
                                                if _e134_ {
                                                    phi_8228_ = _e4002_;
                                                    phi_8229_ = _e4004_;
                                                } else {
                                                    let _e4027_ = (_e4009_ + 2u);
                                                    let _e4028_ = (_e4027_ < _e100_);
                                                    if _e4028_ {
                                                        if _e4028_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4031_ = upstream_adjs.member[_e4027_];
                                                        phi_8184_ = _e4031_;
                                                    } else {
                                                        phi_8184_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4033_ = phi_8184_;
                                                    let _e4035_ = (_e4009_ + 3u);
                                                    let _e4036_ = (_e4035_ < _e100_);
                                                    if _e4036_ {
                                                        if _e4036_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e4039_ = upstream_adjs.member[_e4035_];
                                                        phi_8212_ = _e4039_;
                                                    } else {
                                                        phi_8212_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e4041_ = phi_8212_;
                                                    phi_8228_ = (_e4002_ + _e4041_);
                                                    phi_8229_ = (_e4004_ + _e4033_);
                                                }
                                                let _e4044_ = phi_8228_;
                                                let _e4046_ = phi_8229_;
                                                phi_8230_ = _e4044_;
                                                phi_8231_ = _e4046_;
                                                phi_8232_ = (vec4<f32>((_e3907_.member_1_.x * _e193_.x), (_e3907_.member_1_.y * _e193_.y), (_e3907_.member_1_.z * _e193_.z), (_e3907_.member_1_.w * _e193_.w)) + _e4024_);
                                                phi_8233_ = (vec4<f32>((_e3907_.member_1_.x * _e186_.x), (_e3907_.member_1_.y * _e186_.y), (_e3907_.member_1_.z * _e186_.z), (_e3907_.member_1_.w * _e186_.w)) + _e4015_);
                                            } else {
                                                phi_8230_ = _e4002_;
                                                phi_8231_ = _e4004_;
                                                phi_8232_ = (_e3907_.member_1_ * _e193_);
                                                phi_8233_ = (_e3907_.member_1_ * _e186_);
                                            }
                                            let _e4048_ = phi_8230_;
                                            let _e4050_ = phi_8231_;
                                            let _e4052_ = phi_8232_;
                                            let _e4054_ = phi_8233_;
                                            phi_8234_ = _e4048_;
                                            phi_8235_ = _e4050_;
                                            phi_8236_ = _e4052_;
                                            phi_8237_ = _e4054_;
                                            phi_8238_ = _e4006_;
                                            phi_8239_ = (_e3907_.member_1_ * _e200_);
                                            phi_8240_ = vec4<f32>(((_e3907_.member_1_.x * _e723_.x) + (_e3907_.member_2_.x * _e721_.x)), ((_e3907_.member_1_.y * _e723_.y) + (_e3907_.member_2_.y * _e721_.y)), ((_e3907_.member_1_.z * _e723_.z) + (_e3907_.member_2_.z * _e721_.z)), ((_e3907_.member_1_.w * _e723_.w) + (_e3907_.member_2_.w * _e721_.w)));
                                            phi_8241_ = vec4<f32>(((_e3907_.member_1_.x * _e3231_.x) + (_e3907_.member_2_.x * _e3950_.x)), ((_e3907_.member_1_.y * _e3236_.y) + (_e3907_.member_2_.y * _e3954_.y)), ((_e3907_.member_1_.z * _e3241_.z) + (_e3907_.member_2_.z * _e3958_.z)), ((_e3907_.member_1_.w * _e3246_.w) + (_e3907_.member_2_.w * _e3962_.w)));
                                            phi_8242_ = vec4<f32>(((_e3907_.member_1_.x * _e3207_.x) + (_e3907_.member_2_.x * _e3922_.x)), ((_e3907_.member_1_.y * _e3212_.y) + (_e3907_.member_2_.y * _e3927_.y)), ((_e3907_.member_1_.z * _e3217_.z) + (_e3907_.member_2_.z * _e3932_.z)), ((_e3907_.member_1_.w * _e3222_.w) + (_e3907_.member_2_.w * _e3937_.w)));
                                            phi_8243_ = _e3907_.member_3_;
                                            phi_8244_ = _e3907_.member;
                                            phi_8245_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_8246_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e4104_ = phi_8234_;
                                        let _e4106_ = phi_8235_;
                                        let _e4108_ = phi_8236_;
                                        let _e4110_ = phi_8237_;
                                        let _e4112_ = phi_8238_;
                                        let _e4114_ = phi_8239_;
                                        let _e4116_ = phi_8240_;
                                        let _e4118_ = phi_8241_;
                                        let _e4120_ = phi_8242_;
                                        let _e4122_ = phi_8243_;
                                        let _e4124_ = phi_8244_;
                                        let _e4126_ = phi_8245_;
                                        let _e4128_ = phi_8246_;
                                        phi_8247_ = _e4104_;
                                        phi_8248_ = _e4106_;
                                        phi_8249_ = _e4108_;
                                        phi_8250_ = _e4110_;
                                        phi_8251_ = _e4112_;
                                        phi_8252_ = _e4114_;
                                        phi_8253_ = _e4116_;
                                        phi_8254_ = _e4118_;
                                        phi_8255_ = _e4120_;
                                        phi_8256_ = _e4122_;
                                        phi_8257_ = _e4124_;
                                        phi_8258_ = _e4126_;
                                        phi_8259_ = _e4128_;
                                    } else {
                                        phi_8247_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8248_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8249_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8250_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8251_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8252_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8253_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8255_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8256_ = 0f;
                                        phi_8257_ = array<vec4<f32>, 4>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                        phi_8258_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_8259_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e4130_ = phi_8247_;
                                    let _e4132_ = phi_8248_;
                                    let _e4134_ = phi_8249_;
                                    let _e4136_ = phi_8250_;
                                    let _e4138_ = phi_8251_;
                                    let _e4140_ = phi_8252_;
                                    let _e4142_ = phi_8253_;
                                    let _e4144_ = phi_8254_;
                                    let _e4146_ = phi_8255_;
                                    let _e4148_ = phi_8256_;
                                    let _e4150_ = phi_8257_;
                                    let _e4152_ = phi_8258_;
                                    let _e4154_ = phi_8259_;
                                    phi_19535_ = _e3175_;
                                    phi_8261_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8264_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8266_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8268_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8270_ = _e4138_;
                                    phi_8272_ = _e4140_;
                                    phi_8274_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8276_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8278_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8280_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8282_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    phi_8284_ = 0u;
                                    loop {
                                        let _e4156_ = phi_19535_;
                                        let _e4158_ = phi_8261_;
                                        let _e4160_ = phi_8264_;
                                        let _e4162_ = phi_8266_;
                                        let _e4164_ = phi_8268_;
                                        let _e4166_ = phi_8270_;
                                        let _e4168_ = phi_8272_;
                                        let _e4170_ = phi_8274_;
                                        let _e4172_ = phi_8276_;
                                        let _e4174_ = phi_8278_;
                                        let _e4176_ = phi_8280_;
                                        let _e4178_ = phi_8282_;
                                        let _e4180_ = phi_8284_;
                                        local_40_ = _e4168_;
                                        local_41_ = _e4168_;
                                        local_42_ = _e4168_;
                                        local_43_ = _e4168_;
                                        local_44_ = _e4166_;
                                        local_45_ = _e4166_;
                                        local_46_ = _e4166_;
                                        local_47_ = _e4166_;
                                        local_48_ = _e4168_;
                                        local_49_ = _e4166_;
                                        local_50_ = _e4168_;
                                        local_51_ = _e4166_;
                                        local_52_ = _e4168_;
                                        local_53_ = _e4166_;
                                        local_54_ = _e4168_;
                                        local_55_ = _e4166_;
                                        local_56_ = _e4168_;
                                        local_57_ = _e4168_;
                                        local_58_ = _e4168_;
                                        local_59_ = _e4168_;
                                        local_60_ = _e4168_;
                                        local_61_ = _e4168_;
                                        local_62_ = _e4168_;
                                        local_63_ = _e4164_;
                                        local_64_ = _e4164_;
                                        local_65_ = _e4164_;
                                        local_66_ = _e4164_;
                                        local_67_ = _e4162_;
                                        local_68_ = _e4162_;
                                        local_69_ = _e4162_;
                                        local_70_ = _e4162_;
                                        local_71_ = _e4160_;
                                        local_72_ = _e4160_;
                                        local_73_ = _e4160_;
                                        local_74_ = _e4160_;
                                        local_75_ = _e4158_;
                                        local_76_ = _e4158_;
                                        local_77_ = _e4158_;
                                        local_78_ = _e4158_;
                                        local_79_ = _e4164_;
                                        local_80_ = _e4164_;
                                        local_81_ = _e4164_;
                                        local_82_ = _e4164_;
                                        local_83_ = _e4160_;
                                        local_84_ = _e4160_;
                                        local_85_ = _e4160_;
                                        local_86_ = _e4160_;
                                        local_87_ = _e4178_;
                                        local_88_ = _e4178_;
                                        local_89_ = _e4178_;
                                        local_90_ = _e4178_;
                                        local_91_ = _e4176_;
                                        local_92_ = _e4176_;
                                        local_93_ = _e4176_;
                                        local_94_ = _e4176_;
                                        local_95_ = _e4174_;
                                        local_96_ = _e4174_;
                                        local_97_ = _e4174_;
                                        local_98_ = _e4174_;
                                        local_99_ = _e4172_;
                                        local_100_ = _e4172_;
                                        local_101_ = _e4172_;
                                        local_102_ = _e4172_;
                                        local_103_ = _e4170_;
                                        local_104_ = _e4170_;
                                        local_105_ = _e4170_;
                                        local_106_ = _e4170_;
                                        let _e4181_ = (_e4180_ < 4u);
                                        if _e4181_ {
                                            let _e4182_ = (_e4180_ & 3u);
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8302_ = _e151_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8302_ = _e151_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8302_ = _e151_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8302_ = _e151_.w;
                                                    break;
                                                }
                                            }
                                            let _e4189_ = phi_8302_;
                                            let _e4190_ = bitcast<u32>(_e4189_);
                                            let _e4191_ = (_e4190_ & 2139095040u);
                                            let _e4192_ = (_e4191_ == 2139095040u);
                                            if _e4192_ {
                                                if ((_e4190_ & 2147483647u) > 2139095040u) {
                                                    phi_8368_ = 0.00001f;
                                                } else {
                                                    if ((_e4190_ & 2147483648u) == 0u) {
                                                        phi_8367_ = 64f;
                                                    } else {
                                                        phi_8367_ = 0.00001f;
                                                    }
                                                    let _e4209_ = phi_8367_;
                                                    phi_8368_ = _e4209_;
                                                }
                                                let _e4211_ = phi_8368_;
                                                phi_8427_ = _e4211_;
                                            } else {
                                                if (_e4189_ < 0.00001f) {
                                                    phi_8426_ = 0.00001f;
                                                } else {
                                                    if (_e4189_ > 64f) {
                                                        phi_8425_ = 64f;
                                                    } else {
                                                        if _e4192_ {
                                                            phi_8419_ = true;
                                                        } else {
                                                            phi_8419_ = (_e4191_ == 0u);
                                                        }
                                                        let _e4197_ = phi_8419_;
                                                        phi_8425_ = bitcast<f32>(select(_e4190_, 0u, _e4197_));
                                                    }
                                                    let _e4201_ = phi_8425_;
                                                    phi_8426_ = _e4201_;
                                                }
                                                let _e4203_ = phi_8426_;
                                                phi_8427_ = _e4203_;
                                            }
                                            let _e4213_ = phi_8427_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8438_ = _e158_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8438_ = _e158_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8438_ = _e158_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8438_ = _e158_.w;
                                                    break;
                                                }
                                            }
                                            let _e4220_ = phi_8438_;
                                            let _e4221_ = bitcast<u32>(_e4220_);
                                            let _e4222_ = (_e4221_ & 2139095040u);
                                            let _e4223_ = (_e4222_ == 2139095040u);
                                            if _e4223_ {
                                                if ((_e4221_ & 2147483647u) > 2139095040u) {
                                                    phi_8504_ = 0f;
                                                } else {
                                                    if ((_e4221_ & 2147483648u) == 0u) {
                                                        phi_8503_ = 8f;
                                                    } else {
                                                        phi_8503_ = 0f;
                                                    }
                                                    let _e4240_ = phi_8503_;
                                                    phi_8504_ = _e4240_;
                                                }
                                                let _e4242_ = phi_8504_;
                                                phi_8563_ = _e4242_;
                                            } else {
                                                if (_e4220_ < 0f) {
                                                    phi_8562_ = 0f;
                                                } else {
                                                    if (_e4220_ > 8f) {
                                                        phi_8561_ = 8f;
                                                    } else {
                                                        if _e4223_ {
                                                            phi_8555_ = true;
                                                        } else {
                                                            phi_8555_ = (_e4222_ == 0u);
                                                        }
                                                        let _e4228_ = phi_8555_;
                                                        phi_8561_ = bitcast<f32>(select(_e4221_, 0u, _e4228_));
                                                    }
                                                    let _e4232_ = phi_8561_;
                                                    phi_8562_ = _e4232_;
                                                }
                                                let _e4234_ = phi_8562_;
                                                phi_8563_ = _e4234_;
                                            }
                                            let _e4244_ = phi_8563_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8574_ = _e165_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8574_ = _e165_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8574_ = _e165_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8574_ = _e165_.w;
                                                    break;
                                                }
                                            }
                                            let _e4251_ = phi_8574_;
                                            let _e4252_ = bitcast<u32>(_e4251_);
                                            let _e4253_ = (_e4252_ & 2139095040u);
                                            let _e4254_ = (_e4253_ == 2139095040u);
                                            if _e4254_ {
                                                if ((_e4252_ & 2147483647u) > 2139095040u) {
                                                    phi_8641_ = 0f;
                                                } else {
                                                    if ((_e4252_ & 2147483648u) == 0u) {
                                                        phi_8640_ = 5f;
                                                    } else {
                                                        phi_8640_ = -5f;
                                                    }
                                                    let _e4271_ = phi_8640_;
                                                    phi_8641_ = _e4271_;
                                                }
                                                let _e4273_ = phi_8641_;
                                                phi_8700_ = _e4273_;
                                            } else {
                                                if (_e4251_ < -5f) {
                                                    phi_8699_ = -5f;
                                                } else {
                                                    if (_e4251_ > 5f) {
                                                        phi_8698_ = 5f;
                                                    } else {
                                                        if _e4254_ {
                                                            phi_8692_ = true;
                                                        } else {
                                                            phi_8692_ = (_e4253_ == 0u);
                                                        }
                                                        let _e4259_ = phi_8692_;
                                                        phi_8698_ = bitcast<f32>(select(_e4252_, 0u, _e4259_));
                                                    }
                                                    let _e4263_ = phi_8698_;
                                                    phi_8699_ = _e4263_;
                                                }
                                                let _e4265_ = phi_8699_;
                                                phi_8700_ = _e4265_;
                                            }
                                            let _e4275_ = phi_8700_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8711_ = _e172_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8711_ = _e172_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8711_ = _e172_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8711_ = _e172_.w;
                                                    break;
                                                }
                                            }
                                            let _e4282_ = phi_8711_;
                                            let _e4283_ = bitcast<u32>(_e4282_);
                                            let _e4284_ = (_e4283_ & 2139095040u);
                                            let _e4285_ = (_e4284_ == 2139095040u);
                                            if _e4285_ {
                                                if ((_e4283_ & 2147483647u) > 2139095040u) {
                                                    phi_8778_ = 0f;
                                                } else {
                                                    if ((_e4283_ & 2147483648u) == 0u) {
                                                        phi_8777_ = 5f;
                                                    } else {
                                                        phi_8777_ = -5f;
                                                    }
                                                    let _e4302_ = phi_8777_;
                                                    phi_8778_ = _e4302_;
                                                }
                                                let _e4304_ = phi_8778_;
                                                phi_8837_ = _e4304_;
                                            } else {
                                                if (_e4282_ < -5f) {
                                                    phi_8836_ = -5f;
                                                } else {
                                                    if (_e4282_ > 5f) {
                                                        phi_8835_ = 5f;
                                                    } else {
                                                        if _e4285_ {
                                                            phi_8829_ = true;
                                                        } else {
                                                            phi_8829_ = (_e4284_ == 0u);
                                                        }
                                                        let _e4290_ = phi_8829_;
                                                        phi_8835_ = bitcast<f32>(select(_e4283_, 0u, _e4290_));
                                                    }
                                                    let _e4294_ = phi_8835_;
                                                    phi_8836_ = _e4294_;
                                                }
                                                let _e4296_ = phi_8836_;
                                                phi_8837_ = _e4296_;
                                            }
                                            let _e4306_ = phi_8837_;
                                            switch bitcast<i32>(_e4182_) {
                                                case 0: {
                                                    phi_8848_ = _e179_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8848_ = _e179_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8848_ = _e179_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8848_ = _e179_.w;
                                                    break;
                                                }
                                            }
                                            let _e4313_ = phi_8848_;
                                            let _e4314_ = bitcast<u32>(_e4313_);
                                            let _e4315_ = (_e4314_ & 2139095040u);
                                            let _e4316_ = (_e4315_ == 2139095040u);
                                            if _e4316_ {
                                                if ((_e4314_ & 2147483647u) > 2139095040u) {
                                                    phi_8914_ = 0f;
                                                } else {
                                                    if ((_e4314_ & 2147483648u) == 0u) {
                                                        phi_8913_ = 16f;
                                                    } else {
                                                        phi_8913_ = 0f;
                                                    }
                                                    let _e4333_ = phi_8913_;
                                                    phi_8914_ = _e4333_;
                                                }
                                                let _e4335_ = phi_8914_;
                                                phi_8973_ = _e4335_;
                                            } else {
                                                if (_e4313_ < 0f) {
                                                    phi_8972_ = 0f;
                                                } else {
                                                    if (_e4313_ > 16f) {
                                                        phi_8971_ = 16f;
                                                    } else {
                                                        if _e4316_ {
                                                            phi_8965_ = true;
                                                        } else {
                                                            phi_8965_ = (_e4315_ == 0u);
                                                        }
                                                        let _e4321_ = phi_8965_;
                                                        phi_8971_ = bitcast<f32>(select(_e4314_, 0u, _e4321_));
                                                    }
                                                    let _e4325_ = phi_8971_;
                                                    phi_8972_ = _e4325_;
                                                }
                                                let _e4327_ = phi_8972_;
                                                phi_8973_ = _e4327_;
                                            }
                                            let _e4337_ = phi_8973_;
                                            if _e282_ {
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_8987_ = _e800_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_8987_ = _e800_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_8987_ = _e800_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_8987_ = _e800_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4344_ = phi_8987_;
                                                phi_8988_ = _e4344_;
                                            } else {
                                                phi_8988_ = 0f;
                                            }
                                            let _e4346_ = phi_8988_;
                                            if _e282_ {
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_9002_ = _e798_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9002_ = _e798_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9002_ = _e798_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9002_ = _e798_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4353_ = phi_9002_;
                                                phi_9003_ = _e4353_;
                                            } else {
                                                phi_9003_ = 0f;
                                            }
                                            let _e4355_ = phi_9003_;
                                            let _e4356_ = bitcast<u32>(_e4346_);
                                            let _e4357_ = (_e4356_ & 2139095040u);
                                            let _e4358_ = (_e4357_ == 2139095040u);
                                            if _e4358_ {
                                                if ((_e4356_ & 2147483647u) > 2139095040u) {
                                                    phi_9070_ = 0f;
                                                } else {
                                                    if ((_e4356_ & 2147483648u) == 0u) {
                                                        phi_9069_ = 64f;
                                                    } else {
                                                        phi_9069_ = -64f;
                                                    }
                                                    let _e4375_ = phi_9069_;
                                                    phi_9070_ = _e4375_;
                                                }
                                                let _e4377_ = phi_9070_;
                                                phi_9129_ = _e4377_;
                                            } else {
                                                if (_e4346_ < -64f) {
                                                    phi_9128_ = -64f;
                                                } else {
                                                    if (_e4346_ > 64f) {
                                                        phi_9127_ = 64f;
                                                    } else {
                                                        if _e4358_ {
                                                            phi_9121_ = true;
                                                        } else {
                                                            phi_9121_ = (_e4357_ == 0u);
                                                        }
                                                        let _e4363_ = phi_9121_;
                                                        phi_9127_ = bitcast<f32>(select(_e4356_, 0u, _e4363_));
                                                    }
                                                    let _e4367_ = phi_9127_;
                                                    phi_9128_ = _e4367_;
                                                }
                                                let _e4369_ = phi_9128_;
                                                phi_9129_ = _e4369_;
                                            }
                                            let _e4379_ = phi_9129_;
                                            let _e4380_ = bitcast<u32>(_e4355_);
                                            let _e4381_ = (_e4380_ & 2139095040u);
                                            let _e4382_ = (_e4381_ == 2139095040u);
                                            if _e4382_ {
                                                if ((_e4380_ & 2147483647u) > 2139095040u) {
                                                    phi_9196_ = 0f;
                                                } else {
                                                    if ((_e4380_ & 2147483648u) == 0u) {
                                                        phi_9195_ = 64f;
                                                    } else {
                                                        phi_9195_ = -64f;
                                                    }
                                                    let _e4399_ = phi_9195_;
                                                    phi_9196_ = _e4399_;
                                                }
                                                let _e4401_ = phi_9196_;
                                                phi_9255_ = _e4401_;
                                            } else {
                                                if (_e4355_ < -64f) {
                                                    phi_9254_ = -64f;
                                                } else {
                                                    if (_e4355_ > 64f) {
                                                        phi_9253_ = 64f;
                                                    } else {
                                                        if _e4382_ {
                                                            phi_9247_ = true;
                                                        } else {
                                                            phi_9247_ = (_e4381_ == 0u);
                                                        }
                                                        let _e4387_ = phi_9247_;
                                                        phi_9253_ = bitcast<f32>(select(_e4380_, 0u, _e4387_));
                                                    }
                                                    let _e4391_ = phi_9253_;
                                                    phi_9254_ = _e4391_;
                                                }
                                                let _e4393_ = phi_9254_;
                                                phi_9255_ = _e4393_;
                                            }
                                            let _e4403_ = phi_9255_;
                                            let _e4406_ = ((_e4275_ * _e4379_) + (_e4306_ * _e4403_));
                                            let _e4407_ = (_e4406_ >= -5f);
                                            if _e4407_ {
                                                phi_9264_ = (_e4406_ <= 5f);
                                            } else {
                                                phi_9264_ = false;
                                            }
                                            let _e4410_ = phi_9264_;
                                            let _e4411_ = select(-5f, _e4406_, _e4407_);
                                            let _e4413_ = select(5f, _e4411_, (_e4411_ <= 5f));
                                            let _e4415_ = bitcast<u32>((_e4413_ + 12582912f));
                                            let _e4419_ = (_e4413_ - f32((bitcast<i32>(_e4415_) - 1262485504i)));
                                            let _e4434_ = (bitcast<f32>(((_e4415_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e4419_)) * _e4419_)) * _e4419_)) * _e4419_)) * _e4419_)));
                                            let _e4435_ = (_e4213_ * _e4434_);
                                            if (_e4435_ >= 0.00001f) {
                                                phi_9301_ = (_e4435_ <= 64f);
                                            } else {
                                                phi_9301_ = false;
                                            }
                                            let _e4439_ = phi_9301_;
                                            let _e4440_ = bitcast<u32>(_e4435_);
                                            let _e4441_ = (_e4440_ & 2139095040u);
                                            let _e4442_ = (_e4441_ == 2139095040u);
                                            if _e4442_ {
                                                if ((_e4440_ & 2147483647u) > 2139095040u) {
                                                    phi_9367_ = 0.00001f;
                                                } else {
                                                    if ((_e4440_ & 2147483648u) == 0u) {
                                                        phi_9366_ = 64f;
                                                    } else {
                                                        phi_9366_ = 0.00001f;
                                                    }
                                                    let _e4459_ = phi_9366_;
                                                    phi_9367_ = _e4459_;
                                                }
                                                let _e4461_ = phi_9367_;
                                                phi_9426_ = _e4461_;
                                            } else {
                                                if (_e4435_ < 0.00001f) {
                                                    phi_9425_ = 0.00001f;
                                                } else {
                                                    if (_e4435_ > 64f) {
                                                        phi_9424_ = 64f;
                                                    } else {
                                                        if _e4442_ {
                                                            phi_9418_ = true;
                                                        } else {
                                                            phi_9418_ = (_e4441_ == 0u);
                                                        }
                                                        let _e4447_ = phi_9418_;
                                                        phi_9424_ = bitcast<f32>(select(_e4440_, 0u, _e4447_));
                                                    }
                                                    let _e4451_ = phi_9424_;
                                                    phi_9425_ = _e4451_;
                                                }
                                                let _e4453_ = phi_9425_;
                                                phi_9426_ = _e4453_;
                                            }
                                            let _e4463_ = phi_9426_;
                                            let _e4464_ = (_e4379_ > 0f);
                                            let _e4465_ = select(0f, _e4379_, _e4464_);
                                            let _e4467_ = (_e4244_ + (_e4337_ * _e4465_));
                                            if (_e4467_ >= 0f) {
                                                phi_9439_ = (_e4467_ <= 64f);
                                            } else {
                                                phi_9439_ = false;
                                            }
                                            let _e4471_ = phi_9439_;
                                            let _e4472_ = bitcast<u32>(_e4467_);
                                            let _e4473_ = (_e4472_ & 2139095040u);
                                            let _e4474_ = (_e4473_ == 2139095040u);
                                            if _e4474_ {
                                                if ((_e4472_ & 2147483647u) > 2139095040u) {
                                                    phi_9505_ = 0f;
                                                } else {
                                                    if ((_e4472_ & 2147483648u) == 0u) {
                                                        phi_9504_ = 64f;
                                                    } else {
                                                        phi_9504_ = 0f;
                                                    }
                                                    let _e4491_ = phi_9504_;
                                                    phi_9505_ = _e4491_;
                                                }
                                                let _e4493_ = phi_9505_;
                                                phi_9564_ = _e4493_;
                                            } else {
                                                if (_e4467_ < 0f) {
                                                    phi_9563_ = 0f;
                                                } else {
                                                    if (_e4467_ > 64f) {
                                                        phi_9562_ = 64f;
                                                    } else {
                                                        if _e4474_ {
                                                            phi_9556_ = true;
                                                        } else {
                                                            phi_9556_ = (_e4473_ == 0u);
                                                        }
                                                        let _e4479_ = phi_9556_;
                                                        phi_9562_ = bitcast<f32>(select(_e4472_, 0u, _e4479_));
                                                    }
                                                    let _e4483_ = phi_9562_;
                                                    phi_9563_ = _e4483_;
                                                }
                                                let _e4485_ = phi_9563_;
                                                phi_9564_ = _e4485_;
                                            }
                                            let _e4495_ = phi_9564_;
                                            let _e4498_ = (1f + (_e4463_ * (_e4463_ + _e4495_)));
                                            let _e4501_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4498_)));
                                            let _e4505_ = (_e4501_ + (_e4501_ * (1f - (_e4498_ * _e4501_))));
                                            let _e4509_ = (_e4505_ + (_e4505_ * (1f - (_e4498_ * _e4505_))));
                                            let _e4510_ = (_e4463_ * _e4509_);
                                            let _e4511_ = (_e4463_ * _e4510_);
                                            if _e291_ {
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_9594_ = _e4136_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9594_ = _e4136_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9594_ = _e4136_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9594_ = _e4136_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4518_ = phi_9594_;
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_9605_ = _e4134_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9605_ = _e4134_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9605_ = _e4134_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9605_ = _e4134_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4525_ = phi_9605_;
                                                switch bitcast<i32>(_e4182_) {
                                                    case 0: {
                                                        phi_9616_ = _e4154_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9616_ = _e4154_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9616_ = _e4154_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9616_ = _e4154_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4532_ = phi_9616_;
                                                let _e4533_ = (_e4510_ + _e4510_);
                                                let _e4536_ = (_e4525_ - (_e4495_ * _e4532_));
                                                let _e4537_ = (_e4518_ - _e4532_);
                                                phi_9635_ = type_20_(((_e4509_ + _e4509_) - 1f), _e4533_, -(_e4533_), (1f - (_e4511_ + _e4511_)), ((_e4509_ * _e4536_) + (_e4510_ * _e4537_)), (_e4537_ - ((_e4510_ * _e4536_) + (_e4511_ * _e4537_))));
                                            } else {
                                                phi_9635_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4551_ = phi_9635_;
                                            let _e4556_ = ((_e129_ * 8u) + (((_e128_ * _e122_) + _e143_) * 16u));
                                            let _e4558_ = (_e4556_ + (_e4180_ * 2u));
                                            let _e4559_ = (_e137_ == 0u);
                                            if _e4559_ {
                                                phi_9666_ = array<f32, 2>(0f, 0f);
                                            } else {
                                                let _e4560_ = (_e4558_ + 1u);
                                                let _e4561_ = (_e4560_ < _e106_);
                                                if _e4561_ {
                                                    if _e4561_ {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e4564_ = tile_adj_boundaries.member[_e4560_];
                                                    phi_9662_ = _e4564_;
                                                } else {
                                                    phi_9662_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4566_ = phi_9662_;
                                                phi_9666_ = array<f32, 2>(_e4566_.z, _e4566_.w);
                                            }
                                            let _e4571_ = phi_9666_;
                                            let _e4572_ = (_e108_ & 255u);
                                            let _e4574_ = (_e4572_ >> bitcast<u32>(1i));
                                            let _e4576_ = ((_e4572_ & 1u) != 0u);
                                            if _e4576_ {
                                                let _e4577_ = (_e4574_ & 127u);
                                                if (_e4577_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4577_] = _e4551_.member;
                                                let _e4582_ = (128u + _e4577_);
                                                if (_e4582_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4582_] = _e4551_.member_1_;
                                                let _e4586_ = (256u + _e4577_);
                                                if (_e4586_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4586_] = _e4551_.member_2_;
                                                let _e4590_ = (384u + _e4577_);
                                                if (_e4590_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4590_] = _e4551_.member_3_;
                                                let _e4594_ = (512u + _e4577_);
                                                if (_e4594_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4594_] = _e4551_.member_4_;
                                                let _e4598_ = (640u + _e4577_);
                                                if (_e4598_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4598_] = _e4551_.member_5_;
                                            }
                                            workgroupBarrier();
                                            if _e4576_ {
                                                phi_9811_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                phi_9812_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                            } else {
                                                let _e4601_ = (_e4574_ & 127u);
                                                if (_e4601_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4604_ = scan_scratch[_e4601_];
                                                let _e4605_ = (128u + _e4601_);
                                                if (_e4605_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4608_ = scan_scratch[_e4605_];
                                                let _e4609_ = (256u + _e4601_);
                                                if (_e4609_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4612_ = scan_scratch[_e4609_];
                                                let _e4613_ = (384u + _e4601_);
                                                if (_e4613_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4616_ = scan_scratch[_e4613_];
                                                let _e4617_ = (512u + _e4601_);
                                                if (_e4617_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4620_ = scan_scratch[_e4617_];
                                                let _e4621_ = (640u + _e4601_);
                                                if (_e4621_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4624_ = scan_scratch[_e4621_];
                                                phi_9811_ = type_20_(((_e4551_.member * _e4604_) + (_e4551_.member_1_ * _e4612_)), ((_e4551_.member * _e4608_) + (_e4551_.member_1_ * _e4616_)), ((_e4551_.member_2_ * _e4604_) + (_e4551_.member_3_ * _e4612_)), ((_e4551_.member_2_ * _e4608_) + (_e4551_.member_3_ * _e4616_)), (((_e4551_.member * _e4620_) + (_e4551_.member_1_ * _e4624_)) + _e4551_.member_4_), (((_e4551_.member_2_ * _e4620_) + (_e4551_.member_3_ * _e4624_)) + _e4551_.member_5_));
                                                phi_9812_ = type_20_(_e4604_, _e4608_, _e4612_, _e4616_, _e4620_, _e4624_);
                                            }
                                            let _e4654_ = phi_9811_;
                                            let _e4656_ = phi_9812_;
                                            workgroupBarrier();
                                            if _e4576_ {
                                            } else {
                                                let _e4657_ = (_e4574_ & 127u);
                                                if (_e4657_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4657_] = _e4654_.member;
                                                let _e4662_ = (128u + _e4657_);
                                                if (_e4662_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4662_] = _e4654_.member_1_;
                                                let _e4666_ = (256u + _e4657_);
                                                if (_e4666_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4666_] = _e4654_.member_2_;
                                                let _e4670_ = (384u + _e4657_);
                                                if (_e4670_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4670_] = _e4654_.member_3_;
                                                let _e4674_ = (512u + _e4657_);
                                                if (_e4674_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4674_] = _e4654_.member_4_;
                                                let _e4678_ = (640u + _e4657_);
                                                if (_e4678_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e4678_] = _e4654_.member_5_;
                                            }
                                            workgroupBarrier();
                                            let _e4681_ = (_e4572_ < 128u);
                                            if _e4681_ {
                                                let _e4682_ = (_e4572_ & 127u);
                                                if (_e4682_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4685_ = scan_scratch[_e4682_];
                                                let _e4686_ = (128u + _e4682_);
                                                if (_e4686_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4689_ = scan_scratch[_e4686_];
                                                let _e4690_ = (256u + _e4682_);
                                                if (_e4690_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4693_ = scan_scratch[_e4690_];
                                                let _e4694_ = (384u + _e4682_);
                                                if (_e4694_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4697_ = scan_scratch[_e4694_];
                                                let _e4698_ = (512u + _e4682_);
                                                if (_e4698_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4701_ = scan_scratch[_e4698_];
                                                let _e4702_ = (640u + _e4682_);
                                                if (_e4702_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4705_ = scan_scratch[_e4702_];
                                                phi_9918_ = type_20_(_e4685_, _e4689_, _e4693_, _e4697_, _e4701_, _e4705_);
                                            } else {
                                                phi_9918_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4708_ = phi_9918_;
                                            phi_9920_ = 1u;
                                            phi_9923_ = _e4708_;
                                            loop {
                                                let _e4710_ = phi_9920_;
                                                let _e4712_ = phi_9923_;
                                                let _e4713_ = (_e4710_ < 128u);
                                                if _e4713_ {
                                                    if _e4681_ {
                                                        let _e4714_ = (_e4572_ + _e4710_);
                                                        let _e4715_ = (_e4714_ < 128u);
                                                        if _e4715_ {
                                                            let _e4716_ = (_e4714_ & 127u);
                                                            if (_e4716_ < 1024u) {
                                                            } else {
                                                                phi_19468_ = true;
                                                                break;
                                                            }
                                                            let _e4719_ = scan_scratch[_e4716_];
                                                            let _e4720_ = (128u + _e4716_);
                                                            if (_e4720_ < 1024u) {
                                                            } else {
                                                                phi_19468_ = true;
                                                                break;
                                                            }
                                                            let _e4723_ = scan_scratch[_e4720_];
                                                            let _e4724_ = (256u + _e4716_);
                                                            if (_e4724_ < 1024u) {
                                                            } else {
                                                                phi_19468_ = true;
                                                                break;
                                                            }
                                                            let _e4727_ = scan_scratch[_e4724_];
                                                            let _e4728_ = (384u + _e4716_);
                                                            if (_e4728_ < 1024u) {
                                                            } else {
                                                                phi_19468_ = true;
                                                                break;
                                                            }
                                                            let _e4731_ = scan_scratch[_e4728_];
                                                            let _e4732_ = (512u + _e4716_);
                                                            if (_e4732_ < 1024u) {
                                                            } else {
                                                                phi_19468_ = true;
                                                                break;
                                                            }
                                                            let _e4735_ = scan_scratch[_e4732_];
                                                            let _e4736_ = (640u + _e4716_);
                                                            if (_e4736_ < 1024u) {
                                                            } else {
                                                                phi_19468_ = true;
                                                                break;
                                                            }
                                                            let _e4739_ = scan_scratch[_e4736_];
                                                            phi_10024_ = type_20_(((_e4712_.member * _e4719_) + (_e4712_.member_1_ * _e4727_)), ((_e4712_.member * _e4723_) + (_e4712_.member_1_ * _e4731_)), ((_e4712_.member_2_ * _e4719_) + (_e4712_.member_3_ * _e4727_)), ((_e4712_.member_2_ * _e4723_) + (_e4712_.member_3_ * _e4731_)), (((_e4712_.member * _e4735_) + (_e4712_.member_1_ * _e4739_)) + _e4712_.member_4_), (((_e4712_.member_2_ * _e4735_) + (_e4712_.member_3_ * _e4739_)) + _e4712_.member_5_));
                                                        } else {
                                                            phi_10024_ = type_20_();
                                                        }
                                                        let _e4768_ = phi_10024_;
                                                        phi_10026_ = _e4768_;
                                                        phi_10027_ = select(true, false, _e4715_);
                                                    } else {
                                                        phi_10026_ = type_20_();
                                                        phi_10027_ = true;
                                                    }
                                                    let _e4771_ = phi_10026_;
                                                    let _e4773_ = phi_10027_;
                                                    if _e4773_ {
                                                        phi_10031_ = _e4712_;
                                                    } else {
                                                        phi_10031_ = _e4771_;
                                                    }
                                                    let _e4775_ = phi_10031_;
                                                    workgroupBarrier();
                                                    if _e4681_ {
                                                        let _e4776_ = (_e4572_ & 127u);
                                                        if (_e4776_ < 1024u) {
                                                        } else {
                                                            phi_19468_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4776_] = _e4775_.member;
                                                        let _e4781_ = (128u + _e4776_);
                                                        if (_e4781_ < 1024u) {
                                                        } else {
                                                            phi_19468_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4781_] = _e4775_.member_1_;
                                                        let _e4785_ = (256u + _e4776_);
                                                        if (_e4785_ < 1024u) {
                                                        } else {
                                                            phi_19468_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4785_] = _e4775_.member_2_;
                                                        let _e4789_ = (384u + _e4776_);
                                                        if (_e4789_ < 1024u) {
                                                        } else {
                                                            phi_19468_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4789_] = _e4775_.member_3_;
                                                        let _e4793_ = (512u + _e4776_);
                                                        if (_e4793_ < 1024u) {
                                                        } else {
                                                            phi_19468_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4793_] = _e4775_.member_4_;
                                                        let _e4797_ = (640u + _e4776_);
                                                        if (_e4797_ < 1024u) {
                                                        } else {
                                                            phi_19468_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4797_] = _e4775_.member_5_;
                                                        phi_10084_ = _e4775_;
                                                    } else {
                                                        phi_10084_ = _e4712_;
                                                    }
                                                    let _e4801_ = phi_10084_;
                                                    workgroupBarrier();
                                                    phi_9921_ = (_e4710_ << bitcast<u32>(1i));
                                                    phi_9924_ = _e4801_;
                                                } else {
                                                    phi_9921_ = u32();
                                                    phi_9924_ = type_20_();
                                                }
                                                let _e4805_ = phi_9921_;
                                                let _e4807_ = phi_9924_;
                                                phi_9920_ = _e4805_;
                                                phi_9923_ = _e4807_;
                                                phi_19468_ = _e4156_;
                                                if !(_e4713_) {
                                                    break;
                                                }
                                            }
                                            let _e4810_ = phi_19468_;
                                            phi_19879_ = _e4810_;
                                            if _e4810_ {
                                                break;
                                            }
                                            let _e4811_ = (_e4574_ + 1u);
                                            let _e4812_ = (_e4811_ < 128u);
                                            if _e4812_ {
                                                let _e4813_ = (_e4811_ & 127u);
                                                if (_e4813_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4816_ = scan_scratch[_e4813_];
                                                let _e4817_ = (128u + _e4813_);
                                                if (_e4817_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4820_ = scan_scratch[_e4817_];
                                                let _e4821_ = (256u + _e4813_);
                                                if (_e4821_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4824_ = scan_scratch[_e4821_];
                                                let _e4825_ = (384u + _e4813_);
                                                if (_e4825_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4828_ = scan_scratch[_e4825_];
                                                let _e4829_ = (512u + _e4813_);
                                                if (_e4829_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4832_ = scan_scratch[_e4829_];
                                                let _e4833_ = (640u + _e4813_);
                                                if (_e4833_ < 1024u) {
                                                } else {
                                                    phi_19879_ = true;
                                                    break;
                                                }
                                                let _e4836_ = scan_scratch[_e4833_];
                                                phi_10142_ = type_20_(_e4816_, _e4820_, _e4824_, _e4828_, _e4832_, _e4836_);
                                            } else {
                                                phi_10142_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                            }
                                            let _e4839_ = phi_10142_;
                                            if _e4576_ {
                                                phi_10193_ = _e4839_;
                                            } else {
                                                phi_10193_ = type_20_(((_e4656_.member * _e4839_.member) + (_e4656_.member_1_ * _e4839_.member_2_)), ((_e4656_.member * _e4839_.member_1_) + (_e4656_.member_1_ * _e4839_.member_3_)), ((_e4656_.member_2_ * _e4839_.member) + (_e4656_.member_3_ * _e4839_.member_2_)), ((_e4656_.member_2_ * _e4839_.member_1_) + (_e4656_.member_3_ * _e4839_.member_3_)), (((_e4656_.member * _e4839_.member_4_) + (_e4656_.member_1_ * _e4839_.member_5_)) + _e4656_.member_4_), (((_e4656_.member_2_ * _e4839_.member_4_) + (_e4656_.member_3_ * _e4839_.member_5_)) + _e4656_.member_5_));
                                            }
                                            let _e4874_ = phi_10193_;
                                            let _e4876_ = scan_scratch[0];
                                            let _e4878_ = scan_scratch[128];
                                            let _e4880_ = scan_scratch[256];
                                            let _e4882_ = scan_scratch[384];
                                            let _e4884_ = scan_scratch[512];
                                            let _e4886_ = scan_scratch[640];
                                            workgroupBarrier();
                                            if _e4559_ {
                                                if (_e108_ == 0u) {
                                                    let _e5278_ = (_e4558_ < _e106_);
                                                    if _e5278_ {
                                                        if _e5278_ {
                                                        } else {
                                                            phi_19879_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e4558_] = vec4<f32>(_e4876_, _e4878_, _e4880_, _e4882_);
                                                    }
                                                    let _e5281_ = (_e4558_ + 1u);
                                                    let _e5283_ = (_e5281_ < _e106_);
                                                    if _e5283_ {
                                                        if _e5283_ {
                                                        } else {
                                                            phi_19879_ = true;
                                                            break;
                                                        }
                                                        tile_adj_boundaries.member[_e5281_] = vec4<f32>(_e4884_, _e4886_, 0f, 0f);
                                                    }
                                                }
                                                phi_10584_ = _e4160_;
                                                phi_10585_ = _e4164_;
                                                phi_10586_ = _e4168_;
                                                phi_10587_ = _e4170_;
                                                phi_10588_ = _e4172_;
                                                phi_10589_ = _e4174_;
                                                phi_10590_ = _e4176_;
                                                phi_10591_ = _e4178_;
                                            } else {
                                                if _e291_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10304_ = _e723_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10304_ = _e723_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10304_ = _e723_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10304_ = _e723_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4909_ = phi_10304_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            let _e4918_ = local_26_;
                                                            phi_10315_ = _e4918_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4915_ = local_25_;
                                                            phi_10315_ = _e4915_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4912_ = local_24_;
                                                            phi_10315_ = _e4912_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4921_ = local_27_;
                                                            phi_10315_ = _e4921_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4924_ = phi_10315_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            let _e4933_ = local_30_;
                                                            phi_10326_ = _e4933_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            let _e4930_ = local_29_;
                                                            phi_10326_ = _e4930_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            let _e4927_ = local_28_;
                                                            phi_10326_ = _e4927_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            let _e4936_ = local_31_;
                                                            phi_10326_ = _e4936_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4939_ = phi_10326_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10337_ = _e4136_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10337_ = _e4136_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10337_ = _e4136_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10337_ = _e4136_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4946_ = phi_10337_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10348_ = _e4134_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10348_ = _e4134_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10348_ = _e4134_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10348_ = _e4134_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4953_ = phi_10348_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10359_ = _e4154_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10359_ = _e4154_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10359_ = _e4154_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10359_ = _e4154_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4960_ = phi_10359_;
                                                    let _e4961_ = (_e4909_ - _e4939_);
                                                    let _e4968_ = ((_e4953_ - (_e4495_ * _e4960_)) + (2f * (((_e4874_.member * _e4571_[0]) + (_e4874_.member_1_ * _e4571_[1])) + _e4874_.member_4_)));
                                                    let _e4971_ = ((_e4946_ - _e4960_) + (2f * (((_e4874_.member_2_ * _e4571_[0]) + (_e4874_.member_3_ * _e4571_[1])) + _e4874_.member_5_)));
                                                    let _e4975_ = (_e4960_ + ((_e4510_ * _e4968_) + (_e4511_ * _e4971_)));
                                                    let _e4980_ = (_e4961_ * _e4971_);
                                                    let _e4982_ = (((_e4961_ * _e4968_) + (_e4924_ * _e4971_)) + (_e4463_ * _e4980_));
                                                    let _e4984_ = ((_e4924_ * _e4968_) + (_e4463_ * _e4982_));
                                                    let _e4986_ = -((_e4509_ * _e4509_));
                                                    let _e5000_ = select(0f, (((_e4510_ * _e4980_) + (_e4509_ * _e4982_)) + ((_e4986_ * ((2f * _e4463_) + _e4495_)) * _e4984_)), _e4439_);
                                                    let _e5001_ = (_e5000_ * _e4434_);
                                                    let _e5002_ = select(0f, ((-(((_e4509_ * _e4924_) + (_e4510_ * _e4961_))) * _e4960_) + ((_e4986_ * _e4463_) * _e4984_)), _e4471_);
                                                    if _e282_ {
                                                        if _e4410_ {
                                                            phi_10417_ = ((_e5000_ * _e4435_) * 0.6931472f);
                                                        } else {
                                                            phi_10417_ = 0f;
                                                        }
                                                        let _e5007_ = phi_10417_;
                                                        if _e4464_ {
                                                            phi_10422_ = (_e5002_ * _e4337_);
                                                        } else {
                                                            phi_10422_ = 0f;
                                                        }
                                                        let _e5010_ = phi_10422_;
                                                        phi_10431_ = type_24_(_e4975_, ((_e5007_ * _e4275_) + _e5010_), (_e5007_ * _e4306_), _e5001_, _e5002_, (_e5007_ * _e4379_), (_e5007_ * _e4403_), (_e5002_ * _e4465_));
                                                    } else {
                                                        phi_10431_ = type_24_(_e4975_, 0f, 0f, _e5001_, _e5002_, 0f, 0f, 0f);
                                                    }
                                                    let _e5019_ = phi_10431_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10451_ = vec4<f32>((_e4168_.x + _e5019_.member), _e4168_.y, _e4168_.z, _e4168_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10451_ = vec4<f32>(_e4168_.x, (_e4168_.y + _e5019_.member), _e4168_.z, _e4168_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10451_ = vec4<f32>(_e4168_.x, _e4168_.y, (_e4168_.z + _e5019_.member), _e4168_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10451_ = vec4<f32>(_e4168_.x, _e4168_.y, _e4168_.z, (_e4168_.w + _e5019_.member));
                                                            break;
                                                        }
                                                    }
                                                    let _e5051_ = phi_10451_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10463_ = vec4<f32>(_e5019_.member_1_, _e4164_.y, _e4164_.z, _e4164_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10463_ = vec4<f32>(_e4164_.x, _e5019_.member_1_, _e4164_.z, _e4164_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10463_ = vec4<f32>(_e4164_.x, _e4164_.y, _e5019_.member_1_, _e4164_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10463_ = vec4<f32>(_e4164_.x, _e4164_.y, _e4164_.z, _e5019_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5075_ = phi_10463_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10475_ = vec4<f32>(_e5019_.member_2_, _e4160_.y, _e4160_.z, _e4160_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10475_ = vec4<f32>(_e4160_.x, _e5019_.member_2_, _e4160_.z, _e4160_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10475_ = vec4<f32>(_e4160_.x, _e4160_.y, _e5019_.member_2_, _e4160_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10475_ = vec4<f32>(_e4160_.x, _e4160_.y, _e4160_.z, _e5019_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e5099_ = phi_10475_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10495_ = vec4<f32>((_e4178_.x + _e5019_.member_3_), _e4178_.y, _e4178_.z, _e4178_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10495_ = vec4<f32>(_e4178_.x, (_e4178_.y + _e5019_.member_3_), _e4178_.z, _e4178_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10495_ = vec4<f32>(_e4178_.x, _e4178_.y, (_e4178_.z + _e5019_.member_3_), _e4178_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10495_ = vec4<f32>(_e4178_.x, _e4178_.y, _e4178_.z, (_e4178_.w + _e5019_.member_3_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5131_ = phi_10495_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10515_ = vec4<f32>((_e4176_.x + _e5019_.member_4_), _e4176_.y, _e4176_.z, _e4176_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10515_ = vec4<f32>(_e4176_.x, (_e4176_.y + _e5019_.member_4_), _e4176_.z, _e4176_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10515_ = vec4<f32>(_e4176_.x, _e4176_.y, (_e4176_.z + _e5019_.member_4_), _e4176_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10515_ = vec4<f32>(_e4176_.x, _e4176_.y, _e4176_.z, (_e4176_.w + _e5019_.member_4_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5163_ = phi_10515_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10535_ = vec4<f32>((_e4174_.x + _e5019_.member_5_), _e4174_.y, _e4174_.z, _e4174_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10535_ = vec4<f32>(_e4174_.x, (_e4174_.y + _e5019_.member_5_), _e4174_.z, _e4174_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10535_ = vec4<f32>(_e4174_.x, _e4174_.y, (_e4174_.z + _e5019_.member_5_), _e4174_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10535_ = vec4<f32>(_e4174_.x, _e4174_.y, _e4174_.z, (_e4174_.w + _e5019_.member_5_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5195_ = phi_10535_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10555_ = vec4<f32>((_e4172_.x + _e5019_.member_6_), _e4172_.y, _e4172_.z, _e4172_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10555_ = vec4<f32>(_e4172_.x, (_e4172_.y + _e5019_.member_6_), _e4172_.z, _e4172_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10555_ = vec4<f32>(_e4172_.x, _e4172_.y, (_e4172_.z + _e5019_.member_6_), _e4172_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10555_ = vec4<f32>(_e4172_.x, _e4172_.y, _e4172_.z, (_e4172_.w + _e5019_.member_6_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5227_ = phi_10555_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10575_ = vec4<f32>((_e4170_.x + _e5019_.member_7_), _e4170_.y, _e4170_.z, _e4170_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10575_ = vec4<f32>(_e4170_.x, (_e4170_.y + _e5019_.member_7_), _e4170_.z, _e4170_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10575_ = vec4<f32>(_e4170_.x, _e4170_.y, (_e4170_.z + _e5019_.member_7_), _e4170_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10575_ = vec4<f32>(_e4170_.x, _e4170_.y, _e4170_.z, (_e4170_.w + _e5019_.member_7_));
                                                            break;
                                                        }
                                                    }
                                                    let _e5259_ = phi_10575_;
                                                    phi_10576_ = _e5099_;
                                                    phi_10577_ = _e5075_;
                                                    phi_10578_ = _e5051_;
                                                    phi_10579_ = _e5259_;
                                                    phi_10580_ = _e5227_;
                                                    phi_10581_ = _e5195_;
                                                    phi_10582_ = _e5163_;
                                                    phi_10583_ = _e5131_;
                                                } else {
                                                    phi_10576_ = _e4160_;
                                                    phi_10577_ = _e4164_;
                                                    phi_10578_ = _e4168_;
                                                    phi_10579_ = _e4170_;
                                                    phi_10580_ = _e4172_;
                                                    phi_10581_ = _e4174_;
                                                    phi_10582_ = _e4176_;
                                                    phi_10583_ = _e4178_;
                                                }
                                                let _e5261_ = phi_10576_;
                                                let _e5263_ = phi_10577_;
                                                let _e5265_ = phi_10578_;
                                                let _e5267_ = phi_10579_;
                                                let _e5269_ = phi_10580_;
                                                let _e5271_ = phi_10581_;
                                                let _e5273_ = phi_10582_;
                                                let _e5275_ = phi_10583_;
                                                phi_10584_ = _e5261_;
                                                phi_10585_ = _e5263_;
                                                phi_10586_ = _e5265_;
                                                phi_10587_ = _e5267_;
                                                phi_10588_ = _e5269_;
                                                phi_10589_ = _e5271_;
                                                phi_10590_ = _e5273_;
                                                phi_10591_ = _e5275_;
                                            }
                                            let _e5287_ = phi_10584_;
                                            let _e5289_ = phi_10585_;
                                            let _e5291_ = phi_10586_;
                                            let _e5293_ = phi_10587_;
                                            let _e5295_ = phi_10588_;
                                            let _e5297_ = phi_10589_;
                                            let _e5299_ = phi_10590_;
                                            let _e5301_ = phi_10591_;
                                            if _e134_ {
                                                phi_19881_ = _e4810_;
                                                phi_12213_ = _e4158_;
                                                phi_12214_ = _e4162_;
                                                phi_12215_ = _e4166_;
                                                phi_12216_ = _e5293_;
                                                phi_12217_ = _e5295_;
                                                phi_12218_ = _e5297_;
                                                phi_12219_ = _e5299_;
                                                phi_12220_ = _e5301_;
                                            } else {
                                                if _e282_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10608_ = _e799_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10608_ = _e799_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10608_ = _e799_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10608_ = _e799_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5308_ = phi_10608_;
                                                    phi_10609_ = _e5308_;
                                                } else {
                                                    phi_10609_ = 0f;
                                                }
                                                let _e5310_ = phi_10609_;
                                                if _e282_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_10623_ = _e797_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_10623_ = _e797_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_10623_ = _e797_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_10623_ = _e797_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5317_ = phi_10623_;
                                                    phi_10624_ = _e5317_;
                                                } else {
                                                    phi_10624_ = 0f;
                                                }
                                                let _e5319_ = phi_10624_;
                                                let _e5320_ = bitcast<u32>(_e5310_);
                                                let _e5321_ = (_e5320_ & 2139095040u);
                                                let _e5322_ = (_e5321_ == 2139095040u);
                                                if _e5322_ {
                                                    if ((_e5320_ & 2147483647u) > 2139095040u) {
                                                        phi_10691_ = 0f;
                                                    } else {
                                                        if ((_e5320_ & 2147483648u) == 0u) {
                                                            phi_10690_ = 64f;
                                                        } else {
                                                            phi_10690_ = -64f;
                                                        }
                                                        let _e5339_ = phi_10690_;
                                                        phi_10691_ = _e5339_;
                                                    }
                                                    let _e5341_ = phi_10691_;
                                                    phi_10750_ = _e5341_;
                                                } else {
                                                    if (_e5310_ < -64f) {
                                                        phi_10749_ = -64f;
                                                    } else {
                                                        if (_e5310_ > 64f) {
                                                            phi_10748_ = 64f;
                                                        } else {
                                                            if _e5322_ {
                                                                phi_10742_ = true;
                                                            } else {
                                                                phi_10742_ = (_e5321_ == 0u);
                                                            }
                                                            let _e5327_ = phi_10742_;
                                                            phi_10748_ = bitcast<f32>(select(_e5320_, 0u, _e5327_));
                                                        }
                                                        let _e5331_ = phi_10748_;
                                                        phi_10749_ = _e5331_;
                                                    }
                                                    let _e5333_ = phi_10749_;
                                                    phi_10750_ = _e5333_;
                                                }
                                                let _e5343_ = phi_10750_;
                                                let _e5344_ = bitcast<u32>(_e5319_);
                                                let _e5345_ = (_e5344_ & 2139095040u);
                                                let _e5346_ = (_e5345_ == 2139095040u);
                                                if _e5346_ {
                                                    if ((_e5344_ & 2147483647u) > 2139095040u) {
                                                        phi_10817_ = 0f;
                                                    } else {
                                                        if ((_e5344_ & 2147483648u) == 0u) {
                                                            phi_10816_ = 64f;
                                                        } else {
                                                            phi_10816_ = -64f;
                                                        }
                                                        let _e5363_ = phi_10816_;
                                                        phi_10817_ = _e5363_;
                                                    }
                                                    let _e5365_ = phi_10817_;
                                                    phi_10876_ = _e5365_;
                                                } else {
                                                    if (_e5319_ < -64f) {
                                                        phi_10875_ = -64f;
                                                    } else {
                                                        if (_e5319_ > 64f) {
                                                            phi_10874_ = 64f;
                                                        } else {
                                                            if _e5346_ {
                                                                phi_10868_ = true;
                                                            } else {
                                                                phi_10868_ = (_e5345_ == 0u);
                                                            }
                                                            let _e5351_ = phi_10868_;
                                                            phi_10874_ = bitcast<f32>(select(_e5344_, 0u, _e5351_));
                                                        }
                                                        let _e5355_ = phi_10874_;
                                                        phi_10875_ = _e5355_;
                                                    }
                                                    let _e5357_ = phi_10875_;
                                                    phi_10876_ = _e5357_;
                                                }
                                                let _e5367_ = phi_10876_;
                                                let _e5370_ = ((_e4275_ * _e5343_) + (_e4306_ * _e5367_));
                                                let _e5371_ = (_e5370_ >= -5f);
                                                if _e5371_ {
                                                    phi_10885_ = (_e5370_ <= 5f);
                                                } else {
                                                    phi_10885_ = false;
                                                }
                                                let _e5374_ = phi_10885_;
                                                let _e5375_ = select(-5f, _e5370_, _e5371_);
                                                let _e5377_ = select(5f, _e5375_, (_e5375_ <= 5f));
                                                let _e5379_ = bitcast<u32>((_e5377_ + 12582912f));
                                                let _e5383_ = (_e5377_ - f32((bitcast<i32>(_e5379_) - 1262485504i)));
                                                let _e5398_ = (bitcast<f32>(((_e5379_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e5383_)) * _e5383_)) * _e5383_)) * _e5383_)) * _e5383_)));
                                                let _e5399_ = (_e4213_ * _e5398_);
                                                if (_e5399_ >= 0.00001f) {
                                                    phi_10922_ = (_e5399_ <= 64f);
                                                } else {
                                                    phi_10922_ = false;
                                                }
                                                let _e5403_ = phi_10922_;
                                                let _e5404_ = bitcast<u32>(_e5399_);
                                                let _e5405_ = (_e5404_ & 2139095040u);
                                                let _e5406_ = (_e5405_ == 2139095040u);
                                                if _e5406_ {
                                                    if ((_e5404_ & 2147483647u) > 2139095040u) {
                                                        phi_10988_ = 0.00001f;
                                                    } else {
                                                        if ((_e5404_ & 2147483648u) == 0u) {
                                                            phi_10987_ = 64f;
                                                        } else {
                                                            phi_10987_ = 0.00001f;
                                                        }
                                                        let _e5423_ = phi_10987_;
                                                        phi_10988_ = _e5423_;
                                                    }
                                                    let _e5425_ = phi_10988_;
                                                    phi_11047_ = _e5425_;
                                                } else {
                                                    if (_e5399_ < 0.00001f) {
                                                        phi_11046_ = 0.00001f;
                                                    } else {
                                                        if (_e5399_ > 64f) {
                                                            phi_11045_ = 64f;
                                                        } else {
                                                            if _e5406_ {
                                                                phi_11039_ = true;
                                                            } else {
                                                                phi_11039_ = (_e5405_ == 0u);
                                                            }
                                                            let _e5411_ = phi_11039_;
                                                            phi_11045_ = bitcast<f32>(select(_e5404_, 0u, _e5411_));
                                                        }
                                                        let _e5415_ = phi_11045_;
                                                        phi_11046_ = _e5415_;
                                                    }
                                                    let _e5417_ = phi_11046_;
                                                    phi_11047_ = _e5417_;
                                                }
                                                let _e5427_ = phi_11047_;
                                                let _e5428_ = (_e5343_ > 0f);
                                                let _e5429_ = select(0f, _e5343_, _e5428_);
                                                let _e5431_ = (_e4244_ + (_e4337_ * _e5429_));
                                                if (_e5431_ >= 0f) {
                                                    phi_11060_ = (_e5431_ <= 64f);
                                                } else {
                                                    phi_11060_ = false;
                                                }
                                                let _e5435_ = phi_11060_;
                                                let _e5436_ = bitcast<u32>(_e5431_);
                                                let _e5437_ = (_e5436_ & 2139095040u);
                                                let _e5438_ = (_e5437_ == 2139095040u);
                                                if _e5438_ {
                                                    if ((_e5436_ & 2147483647u) > 2139095040u) {
                                                        phi_11126_ = 0f;
                                                    } else {
                                                        if ((_e5436_ & 2147483648u) == 0u) {
                                                            phi_11125_ = 64f;
                                                        } else {
                                                            phi_11125_ = 0f;
                                                        }
                                                        let _e5455_ = phi_11125_;
                                                        phi_11126_ = _e5455_;
                                                    }
                                                    let _e5457_ = phi_11126_;
                                                    phi_11185_ = _e5457_;
                                                } else {
                                                    if (_e5431_ < 0f) {
                                                        phi_11184_ = 0f;
                                                    } else {
                                                        if (_e5431_ > 64f) {
                                                            phi_11183_ = 64f;
                                                        } else {
                                                            if _e5438_ {
                                                                phi_11177_ = true;
                                                            } else {
                                                                phi_11177_ = (_e5437_ == 0u);
                                                            }
                                                            let _e5443_ = phi_11177_;
                                                            phi_11183_ = bitcast<f32>(select(_e5436_, 0u, _e5443_));
                                                        }
                                                        let _e5447_ = phi_11183_;
                                                        phi_11184_ = _e5447_;
                                                    }
                                                    let _e5449_ = phi_11184_;
                                                    phi_11185_ = _e5449_;
                                                }
                                                let _e5459_ = phi_11185_;
                                                let _e5462_ = (1f + (_e5427_ * (_e5427_ + _e5459_)));
                                                let _e5465_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5462_)));
                                                let _e5469_ = (_e5465_ + (_e5465_ * (1f - (_e5462_ * _e5465_))));
                                                let _e5473_ = (_e5469_ + (_e5469_ * (1f - (_e5462_ * _e5469_))));
                                                let _e5474_ = (_e5427_ * _e5473_);
                                                let _e5475_ = (_e5427_ * _e5474_);
                                                if _e291_ {
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11215_ = _e4132_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11215_ = _e4132_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11215_ = _e4132_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11215_ = _e4132_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5482_ = phi_11215_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11226_ = _e4130_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11226_ = _e4130_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11226_ = _e4130_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11226_ = _e4130_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5489_ = phi_11226_;
                                                    switch bitcast<i32>(_e4182_) {
                                                        case 0: {
                                                            phi_11237_ = _e4152_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_11237_ = _e4152_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_11237_ = _e4152_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_11237_ = _e4152_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e5496_ = phi_11237_;
                                                    let _e5497_ = (_e5474_ + _e5474_);
                                                    let _e5500_ = (_e5489_ - (_e5459_ * _e5496_));
                                                    let _e5501_ = (_e5482_ - _e5496_);
                                                    phi_11256_ = type_20_(((_e5473_ + _e5473_) - 1f), _e5497_, -(_e5497_), (1f - (_e5475_ + _e5475_)), ((_e5473_ * _e5500_) + (_e5474_ * _e5501_)), (_e5501_ - ((_e5474_ * _e5500_) + (_e5475_ * _e5501_))));
                                                } else {
                                                    phi_11256_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5515_ = phi_11256_;
                                                let _e5518_ = (_e4556_ + ((4u + _e4180_) * 2u));
                                                if _e4559_ {
                                                    phi_11287_ = array<f32, 2>(0f, 0f);
                                                } else {
                                                    let _e5519_ = (_e5518_ + 1u);
                                                    let _e5520_ = (_e5519_ < _e106_);
                                                    if _e5520_ {
                                                        if _e5520_ {
                                                        } else {
                                                            phi_19879_ = true;
                                                            break;
                                                        }
                                                        let _e5523_ = tile_adj_boundaries.member[_e5519_];
                                                        phi_11283_ = _e5523_;
                                                    } else {
                                                        phi_11283_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e5525_ = phi_11283_;
                                                    phi_11287_ = array<f32, 2>(_e5525_.z, _e5525_.w);
                                                }
                                                let _e5530_ = phi_11287_;
                                                if _e4576_ {
                                                    let _e5531_ = (_e4574_ & 127u);
                                                    if (_e5531_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5531_] = _e5515_.member;
                                                    let _e5536_ = (128u + _e5531_);
                                                    if (_e5536_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5536_] = _e5515_.member_1_;
                                                    let _e5540_ = (256u + _e5531_);
                                                    if (_e5540_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5540_] = _e5515_.member_2_;
                                                    let _e5544_ = (384u + _e5531_);
                                                    if (_e5544_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5544_] = _e5515_.member_3_;
                                                    let _e5548_ = (512u + _e5531_);
                                                    if (_e5548_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5548_] = _e5515_.member_4_;
                                                    let _e5552_ = (640u + _e5531_);
                                                    if (_e5552_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5552_] = _e5515_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4576_ {
                                                    phi_11432_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                    phi_11433_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                } else {
                                                    let _e5555_ = (_e4574_ & 127u);
                                                    if (_e5555_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5558_ = scan_scratch[_e5555_];
                                                    let _e5559_ = (128u + _e5555_);
                                                    if (_e5559_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5562_ = scan_scratch[_e5559_];
                                                    let _e5563_ = (256u + _e5555_);
                                                    if (_e5563_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5566_ = scan_scratch[_e5563_];
                                                    let _e5567_ = (384u + _e5555_);
                                                    if (_e5567_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5570_ = scan_scratch[_e5567_];
                                                    let _e5571_ = (512u + _e5555_);
                                                    if (_e5571_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5574_ = scan_scratch[_e5571_];
                                                    let _e5575_ = (640u + _e5555_);
                                                    if (_e5575_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5578_ = scan_scratch[_e5575_];
                                                    phi_11432_ = type_20_(((_e5515_.member * _e5558_) + (_e5515_.member_1_ * _e5566_)), ((_e5515_.member * _e5562_) + (_e5515_.member_1_ * _e5570_)), ((_e5515_.member_2_ * _e5558_) + (_e5515_.member_3_ * _e5566_)), ((_e5515_.member_2_ * _e5562_) + (_e5515_.member_3_ * _e5570_)), (((_e5515_.member * _e5574_) + (_e5515_.member_1_ * _e5578_)) + _e5515_.member_4_), (((_e5515_.member_2_ * _e5574_) + (_e5515_.member_3_ * _e5578_)) + _e5515_.member_5_));
                                                    phi_11433_ = type_20_(_e5558_, _e5562_, _e5566_, _e5570_, _e5574_, _e5578_);
                                                }
                                                let _e5608_ = phi_11432_;
                                                let _e5610_ = phi_11433_;
                                                workgroupBarrier();
                                                if _e4576_ {
                                                } else {
                                                    let _e5611_ = (_e4574_ & 127u);
                                                    if (_e5611_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5611_] = _e5608_.member;
                                                    let _e5616_ = (128u + _e5611_);
                                                    if (_e5616_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5616_] = _e5608_.member_1_;
                                                    let _e5620_ = (256u + _e5611_);
                                                    if (_e5620_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5620_] = _e5608_.member_2_;
                                                    let _e5624_ = (384u + _e5611_);
                                                    if (_e5624_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5624_] = _e5608_.member_3_;
                                                    let _e5628_ = (512u + _e5611_);
                                                    if (_e5628_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5628_] = _e5608_.member_4_;
                                                    let _e5632_ = (640u + _e5611_);
                                                    if (_e5632_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e5632_] = _e5608_.member_5_;
                                                }
                                                workgroupBarrier();
                                                if _e4681_ {
                                                    let _e5635_ = (_e4572_ & 127u);
                                                    if (_e5635_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5638_ = scan_scratch[_e5635_];
                                                    let _e5639_ = (128u + _e5635_);
                                                    if (_e5639_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5642_ = scan_scratch[_e5639_];
                                                    let _e5643_ = (256u + _e5635_);
                                                    if (_e5643_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5646_ = scan_scratch[_e5643_];
                                                    let _e5647_ = (384u + _e5635_);
                                                    if (_e5647_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5650_ = scan_scratch[_e5647_];
                                                    let _e5651_ = (512u + _e5635_);
                                                    if (_e5651_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5654_ = scan_scratch[_e5651_];
                                                    let _e5655_ = (640u + _e5635_);
                                                    if (_e5655_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5658_ = scan_scratch[_e5655_];
                                                    phi_11539_ = type_20_(_e5638_, _e5642_, _e5646_, _e5650_, _e5654_, _e5658_);
                                                } else {
                                                    phi_11539_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5661_ = phi_11539_;
                                                phi_11541_ = 1u;
                                                phi_11544_ = _e5661_;
                                                loop {
                                                    let _e5663_ = phi_11541_;
                                                    let _e5665_ = phi_11544_;
                                                    let _e5666_ = (_e5663_ < 128u);
                                                    if _e5666_ {
                                                        if _e4681_ {
                                                            let _e5667_ = (_e4572_ + _e5663_);
                                                            let _e5668_ = (_e5667_ < 128u);
                                                            if _e5668_ {
                                                                let _e5669_ = (_e5667_ & 127u);
                                                                if (_e5669_ < 1024u) {
                                                                } else {
                                                                    phi_19758_ = true;
                                                                    break;
                                                                }
                                                                let _e5672_ = scan_scratch[_e5669_];
                                                                let _e5673_ = (128u + _e5669_);
                                                                if (_e5673_ < 1024u) {
                                                                } else {
                                                                    phi_19758_ = true;
                                                                    break;
                                                                }
                                                                let _e5676_ = scan_scratch[_e5673_];
                                                                let _e5677_ = (256u + _e5669_);
                                                                if (_e5677_ < 1024u) {
                                                                } else {
                                                                    phi_19758_ = true;
                                                                    break;
                                                                }
                                                                let _e5680_ = scan_scratch[_e5677_];
                                                                let _e5681_ = (384u + _e5669_);
                                                                if (_e5681_ < 1024u) {
                                                                } else {
                                                                    phi_19758_ = true;
                                                                    break;
                                                                }
                                                                let _e5684_ = scan_scratch[_e5681_];
                                                                let _e5685_ = (512u + _e5669_);
                                                                if (_e5685_ < 1024u) {
                                                                } else {
                                                                    phi_19758_ = true;
                                                                    break;
                                                                }
                                                                let _e5688_ = scan_scratch[_e5685_];
                                                                let _e5689_ = (640u + _e5669_);
                                                                if (_e5689_ < 1024u) {
                                                                } else {
                                                                    phi_19758_ = true;
                                                                    break;
                                                                }
                                                                let _e5692_ = scan_scratch[_e5689_];
                                                                phi_11645_ = type_20_(((_e5665_.member * _e5672_) + (_e5665_.member_1_ * _e5680_)), ((_e5665_.member * _e5676_) + (_e5665_.member_1_ * _e5684_)), ((_e5665_.member_2_ * _e5672_) + (_e5665_.member_3_ * _e5680_)), ((_e5665_.member_2_ * _e5676_) + (_e5665_.member_3_ * _e5684_)), (((_e5665_.member * _e5688_) + (_e5665_.member_1_ * _e5692_)) + _e5665_.member_4_), (((_e5665_.member_2_ * _e5688_) + (_e5665_.member_3_ * _e5692_)) + _e5665_.member_5_));
                                                            } else {
                                                                phi_11645_ = type_20_();
                                                            }
                                                            let _e5721_ = phi_11645_;
                                                            phi_11647_ = _e5721_;
                                                            phi_11648_ = select(true, false, _e5668_);
                                                        } else {
                                                            phi_11647_ = type_20_();
                                                            phi_11648_ = true;
                                                        }
                                                        let _e5724_ = phi_11647_;
                                                        let _e5726_ = phi_11648_;
                                                        if _e5726_ {
                                                            phi_11652_ = _e5665_;
                                                        } else {
                                                            phi_11652_ = _e5724_;
                                                        }
                                                        let _e5728_ = phi_11652_;
                                                        workgroupBarrier();
                                                        if _e4681_ {
                                                            let _e5729_ = (_e4572_ & 127u);
                                                            if (_e5729_ < 1024u) {
                                                            } else {
                                                                phi_19758_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5729_] = _e5728_.member;
                                                            let _e5734_ = (128u + _e5729_);
                                                            if (_e5734_ < 1024u) {
                                                            } else {
                                                                phi_19758_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5734_] = _e5728_.member_1_;
                                                            let _e5738_ = (256u + _e5729_);
                                                            if (_e5738_ < 1024u) {
                                                            } else {
                                                                phi_19758_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5738_] = _e5728_.member_2_;
                                                            let _e5742_ = (384u + _e5729_);
                                                            if (_e5742_ < 1024u) {
                                                            } else {
                                                                phi_19758_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5742_] = _e5728_.member_3_;
                                                            let _e5746_ = (512u + _e5729_);
                                                            if (_e5746_ < 1024u) {
                                                            } else {
                                                                phi_19758_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5746_] = _e5728_.member_4_;
                                                            let _e5750_ = (640u + _e5729_);
                                                            if (_e5750_ < 1024u) {
                                                            } else {
                                                                phi_19758_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e5750_] = _e5728_.member_5_;
                                                            phi_11705_ = _e5728_;
                                                        } else {
                                                            phi_11705_ = _e5665_;
                                                        }
                                                        let _e5754_ = phi_11705_;
                                                        workgroupBarrier();
                                                        phi_11542_ = (_e5663_ << bitcast<u32>(1i));
                                                        phi_11545_ = _e5754_;
                                                    } else {
                                                        phi_11542_ = u32();
                                                        phi_11545_ = type_20_();
                                                    }
                                                    let _e5758_ = phi_11542_;
                                                    let _e5760_ = phi_11545_;
                                                    phi_11541_ = _e5758_;
                                                    phi_11544_ = _e5760_;
                                                    phi_19758_ = _e4810_;
                                                    if !(_e5666_) {
                                                        break;
                                                    }
                                                }
                                                let _e5763_ = phi_19758_;
                                                phi_19879_ = _e5763_;
                                                if _e5763_ {
                                                    break;
                                                }
                                                if _e4812_ {
                                                    let _e5764_ = (_e4811_ & 127u);
                                                    if (_e5764_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5767_ = scan_scratch[_e5764_];
                                                    let _e5768_ = (128u + _e5764_);
                                                    if (_e5768_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5771_ = scan_scratch[_e5768_];
                                                    let _e5772_ = (256u + _e5764_);
                                                    if (_e5772_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5775_ = scan_scratch[_e5772_];
                                                    let _e5776_ = (384u + _e5764_);
                                                    if (_e5776_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5779_ = scan_scratch[_e5776_];
                                                    let _e5780_ = (512u + _e5764_);
                                                    if (_e5780_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5783_ = scan_scratch[_e5780_];
                                                    let _e5784_ = (640u + _e5764_);
                                                    if (_e5784_ < 1024u) {
                                                    } else {
                                                        phi_19879_ = true;
                                                        break;
                                                    }
                                                    let _e5787_ = scan_scratch[_e5784_];
                                                    phi_11763_ = type_20_(_e5767_, _e5771_, _e5775_, _e5779_, _e5783_, _e5787_);
                                                } else {
                                                    phi_11763_ = type_20_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e5790_ = phi_11763_;
                                                if _e4576_ {
                                                    phi_11814_ = _e5790_;
                                                } else {
                                                    phi_11814_ = type_20_(((_e5610_.member * _e5790_.member) + (_e5610_.member_1_ * _e5790_.member_2_)), ((_e5610_.member * _e5790_.member_1_) + (_e5610_.member_1_ * _e5790_.member_3_)), ((_e5610_.member_2_ * _e5790_.member) + (_e5610_.member_3_ * _e5790_.member_2_)), ((_e5610_.member_2_ * _e5790_.member_1_) + (_e5610_.member_3_ * _e5790_.member_3_)), (((_e5610_.member * _e5790_.member_4_) + (_e5610_.member_1_ * _e5790_.member_5_)) + _e5610_.member_4_), (((_e5610_.member_2_ * _e5790_.member_4_) + (_e5610_.member_3_ * _e5790_.member_5_)) + _e5610_.member_5_));
                                                }
                                                let _e5825_ = phi_11814_;
                                                let _e5826_ = scan_scratch[0];
                                                let _e5827_ = scan_scratch[128];
                                                let _e5828_ = scan_scratch[256];
                                                let _e5829_ = scan_scratch[384];
                                                let _e5830_ = scan_scratch[512];
                                                let _e5831_ = scan_scratch[640];
                                                workgroupBarrier();
                                                if _e4559_ {
                                                    if (_e108_ == 0u) {
                                                        let _e6223_ = (_e5518_ < _e106_);
                                                        if _e6223_ {
                                                            if _e6223_ {
                                                            } else {
                                                                phi_19879_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e5518_] = vec4<f32>(_e5826_, _e5827_, _e5828_, _e5829_);
                                                        }
                                                        let _e6226_ = (_e5518_ + 1u);
                                                        let _e6228_ = (_e6226_ < _e106_);
                                                        if _e6228_ {
                                                            if _e6228_ {
                                                            } else {
                                                                phi_19879_ = true;
                                                                break;
                                                            }
                                                            tile_adj_boundaries.member[_e6226_] = vec4<f32>(_e5830_, _e5831_, 0f, 0f);
                                                        }
                                                    }
                                                    phi_12205_ = _e4158_;
                                                    phi_12206_ = _e4162_;
                                                    phi_12207_ = _e4166_;
                                                    phi_12208_ = _e5293_;
                                                    phi_12209_ = _e5295_;
                                                    phi_12210_ = _e5297_;
                                                    phi_12211_ = _e5299_;
                                                    phi_12212_ = _e5301_;
                                                } else {
                                                    if _e291_ {
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_11925_ = _e721_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11925_ = _e721_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11925_ = _e721_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11925_ = _e721_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5854_ = phi_11925_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                let _e5863_ = local_34_;
                                                                phi_11936_ = _e5863_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5860_ = local_33_;
                                                                phi_11936_ = _e5860_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5857_ = local_32_;
                                                                phi_11936_ = _e5857_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5866_ = local_35_;
                                                                phi_11936_ = _e5866_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5869_ = phi_11936_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                let _e5878_ = local_38_;
                                                                phi_11947_ = _e5878_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                let _e5875_ = local_37_;
                                                                phi_11947_ = _e5875_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                let _e5872_ = local_36_;
                                                                phi_11947_ = _e5872_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                let _e5881_ = local_39_;
                                                                phi_11947_ = _e5881_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5884_ = phi_11947_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_11958_ = _e4132_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11958_ = _e4132_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11958_ = _e4132_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11958_ = _e4132_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5891_ = phi_11958_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_11969_ = _e4130_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11969_ = _e4130_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11969_ = _e4130_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11969_ = _e4130_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5898_ = phi_11969_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_11980_ = _e4152_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_11980_ = _e4152_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_11980_ = _e4152_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_11980_ = _e4152_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e5905_ = phi_11980_;
                                                        let _e5906_ = (_e5854_ - _e5884_);
                                                        let _e5913_ = ((_e5898_ - (_e5459_ * _e5905_)) + (2f * (((_e5825_.member * _e5530_[0]) + (_e5825_.member_1_ * _e5530_[1])) + _e5825_.member_4_)));
                                                        let _e5916_ = ((_e5891_ - _e5905_) + (2f * (((_e5825_.member_2_ * _e5530_[0]) + (_e5825_.member_3_ * _e5530_[1])) + _e5825_.member_5_)));
                                                        let _e5920_ = (_e5905_ + ((_e5474_ * _e5913_) + (_e5475_ * _e5916_)));
                                                        let _e5925_ = (_e5906_ * _e5916_);
                                                        let _e5927_ = (((_e5906_ * _e5913_) + (_e5869_ * _e5916_)) + (_e5427_ * _e5925_));
                                                        let _e5929_ = ((_e5869_ * _e5913_) + (_e5427_ * _e5927_));
                                                        let _e5931_ = -((_e5473_ * _e5473_));
                                                        let _e5945_ = select(0f, (((_e5474_ * _e5925_) + (_e5473_ * _e5927_)) + ((_e5931_ * ((2f * _e5427_) + _e5459_)) * _e5929_)), _e5403_);
                                                        let _e5946_ = (_e5945_ * _e5398_);
                                                        let _e5947_ = select(0f, ((-(((_e5473_ * _e5869_) + (_e5474_ * _e5906_))) * _e5905_) + ((_e5931_ * _e5427_) * _e5929_)), _e5435_);
                                                        if _e282_ {
                                                            if _e5374_ {
                                                                phi_12038_ = ((_e5945_ * _e5399_) * 0.6931472f);
                                                            } else {
                                                                phi_12038_ = 0f;
                                                            }
                                                            let _e5952_ = phi_12038_;
                                                            if _e5428_ {
                                                                phi_12043_ = (_e5947_ * _e4337_);
                                                            } else {
                                                                phi_12043_ = 0f;
                                                            }
                                                            let _e5955_ = phi_12043_;
                                                            phi_12052_ = type_24_(_e5920_, ((_e5952_ * _e4275_) + _e5955_), (_e5952_ * _e4306_), _e5946_, _e5947_, (_e5952_ * _e5343_), (_e5952_ * _e5367_), (_e5947_ * _e5429_));
                                                        } else {
                                                            phi_12052_ = type_24_(_e5920_, 0f, 0f, _e5946_, _e5947_, 0f, 0f, 0f);
                                                        }
                                                        let _e5964_ = phi_12052_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12072_ = vec4<f32>((_e4166_.x + _e5964_.member), _e4166_.y, _e4166_.z, _e4166_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12072_ = vec4<f32>(_e4166_.x, (_e4166_.y + _e5964_.member), _e4166_.z, _e4166_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12072_ = vec4<f32>(_e4166_.x, _e4166_.y, (_e4166_.z + _e5964_.member), _e4166_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12072_ = vec4<f32>(_e4166_.x, _e4166_.y, _e4166_.z, (_e4166_.w + _e5964_.member));
                                                                break;
                                                            }
                                                        }
                                                        let _e5996_ = phi_12072_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12084_ = vec4<f32>(_e5964_.member_1_, _e4162_.y, _e4162_.z, _e4162_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12084_ = vec4<f32>(_e4162_.x, _e5964_.member_1_, _e4162_.z, _e4162_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12084_ = vec4<f32>(_e4162_.x, _e4162_.y, _e5964_.member_1_, _e4162_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12084_ = vec4<f32>(_e4162_.x, _e4162_.y, _e4162_.z, _e5964_.member_1_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6020_ = phi_12084_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12096_ = vec4<f32>(_e5964_.member_2_, _e4158_.y, _e4158_.z, _e4158_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12096_ = vec4<f32>(_e4158_.x, _e5964_.member_2_, _e4158_.z, _e4158_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12096_ = vec4<f32>(_e4158_.x, _e4158_.y, _e5964_.member_2_, _e4158_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12096_ = vec4<f32>(_e4158_.x, _e4158_.y, _e4158_.z, _e5964_.member_2_);
                                                                break;
                                                            }
                                                        }
                                                        let _e6044_ = phi_12096_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12116_ = vec4<f32>((_e5301_.x + _e5964_.member_3_), _e5301_.y, _e5301_.z, _e5301_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12116_ = vec4<f32>(_e5301_.x, (_e5301_.y + _e5964_.member_3_), _e5301_.z, _e5301_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12116_ = vec4<f32>(_e5301_.x, _e5301_.y, (_e5301_.z + _e5964_.member_3_), _e5301_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12116_ = vec4<f32>(_e5301_.x, _e5301_.y, _e5301_.z, (_e5301_.w + _e5964_.member_3_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6076_ = phi_12116_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12136_ = vec4<f32>((_e5299_.x + _e5964_.member_4_), _e5299_.y, _e5299_.z, _e5299_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12136_ = vec4<f32>(_e5299_.x, (_e5299_.y + _e5964_.member_4_), _e5299_.z, _e5299_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12136_ = vec4<f32>(_e5299_.x, _e5299_.y, (_e5299_.z + _e5964_.member_4_), _e5299_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12136_ = vec4<f32>(_e5299_.x, _e5299_.y, _e5299_.z, (_e5299_.w + _e5964_.member_4_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6108_ = phi_12136_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12156_ = vec4<f32>((_e5297_.x + _e5964_.member_5_), _e5297_.y, _e5297_.z, _e5297_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12156_ = vec4<f32>(_e5297_.x, (_e5297_.y + _e5964_.member_5_), _e5297_.z, _e5297_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12156_ = vec4<f32>(_e5297_.x, _e5297_.y, (_e5297_.z + _e5964_.member_5_), _e5297_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12156_ = vec4<f32>(_e5297_.x, _e5297_.y, _e5297_.z, (_e5297_.w + _e5964_.member_5_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6140_ = phi_12156_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12176_ = vec4<f32>((_e5295_.x + _e5964_.member_6_), _e5295_.y, _e5295_.z, _e5295_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12176_ = vec4<f32>(_e5295_.x, (_e5295_.y + _e5964_.member_6_), _e5295_.z, _e5295_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12176_ = vec4<f32>(_e5295_.x, _e5295_.y, (_e5295_.z + _e5964_.member_6_), _e5295_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12176_ = vec4<f32>(_e5295_.x, _e5295_.y, _e5295_.z, (_e5295_.w + _e5964_.member_6_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6172_ = phi_12176_;
                                                        switch bitcast<i32>(_e4182_) {
                                                            case 0: {
                                                                phi_12196_ = vec4<f32>((_e5293_.x + _e5964_.member_7_), _e5293_.y, _e5293_.z, _e5293_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_12196_ = vec4<f32>(_e5293_.x, (_e5293_.y + _e5964_.member_7_), _e5293_.z, _e5293_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_12196_ = vec4<f32>(_e5293_.x, _e5293_.y, (_e5293_.z + _e5964_.member_7_), _e5293_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_12196_ = vec4<f32>(_e5293_.x, _e5293_.y, _e5293_.z, (_e5293_.w + _e5964_.member_7_));
                                                                break;
                                                            }
                                                        }
                                                        let _e6204_ = phi_12196_;
                                                        phi_12197_ = _e6044_;
                                                        phi_12198_ = _e6020_;
                                                        phi_12199_ = _e5996_;
                                                        phi_12200_ = _e6204_;
                                                        phi_12201_ = _e6172_;
                                                        phi_12202_ = _e6140_;
                                                        phi_12203_ = _e6108_;
                                                        phi_12204_ = _e6076_;
                                                    } else {
                                                        phi_12197_ = _e4158_;
                                                        phi_12198_ = _e4162_;
                                                        phi_12199_ = _e4166_;
                                                        phi_12200_ = _e5293_;
                                                        phi_12201_ = _e5295_;
                                                        phi_12202_ = _e5297_;
                                                        phi_12203_ = _e5299_;
                                                        phi_12204_ = _e5301_;
                                                    }
                                                    let _e6206_ = phi_12197_;
                                                    let _e6208_ = phi_12198_;
                                                    let _e6210_ = phi_12199_;
                                                    let _e6212_ = phi_12200_;
                                                    let _e6214_ = phi_12201_;
                                                    let _e6216_ = phi_12202_;
                                                    let _e6218_ = phi_12203_;
                                                    let _e6220_ = phi_12204_;
                                                    phi_12205_ = _e6206_;
                                                    phi_12206_ = _e6208_;
                                                    phi_12207_ = _e6210_;
                                                    phi_12208_ = _e6212_;
                                                    phi_12209_ = _e6214_;
                                                    phi_12210_ = _e6216_;
                                                    phi_12211_ = _e6218_;
                                                    phi_12212_ = _e6220_;
                                                }
                                                let _e6232_ = phi_12205_;
                                                let _e6234_ = phi_12206_;
                                                let _e6236_ = phi_12207_;
                                                let _e6238_ = phi_12208_;
                                                let _e6240_ = phi_12209_;
                                                let _e6242_ = phi_12210_;
                                                let _e6244_ = phi_12211_;
                                                let _e6246_ = phi_12212_;
                                                phi_19881_ = _e5763_;
                                                phi_12213_ = _e6232_;
                                                phi_12214_ = _e6234_;
                                                phi_12215_ = _e6236_;
                                                phi_12216_ = _e6238_;
                                                phi_12217_ = _e6240_;
                                                phi_12218_ = _e6242_;
                                                phi_12219_ = _e6244_;
                                                phi_12220_ = _e6246_;
                                            }
                                            let _e6248_ = phi_19881_;
                                            let _e6250_ = phi_12213_;
                                            let _e6252_ = phi_12214_;
                                            let _e6254_ = phi_12215_;
                                            let _e6256_ = phi_12216_;
                                            let _e6258_ = phi_12217_;
                                            let _e6260_ = phi_12218_;
                                            let _e6262_ = phi_12219_;
                                            let _e6264_ = phi_12220_;
                                            phi_19880_ = _e6248_;
                                            phi_8262_ = _e6250_;
                                            phi_8265_ = _e5287_;
                                            phi_8267_ = _e6252_;
                                            phi_8269_ = _e5289_;
                                            phi_8271_ = _e6254_;
                                            phi_8273_ = _e5291_;
                                            phi_8275_ = _e6256_;
                                            phi_8277_ = _e6258_;
                                            phi_8279_ = _e6260_;
                                            phi_8281_ = _e6262_;
                                            phi_8283_ = _e6264_;
                                            phi_8285_ = (_e4180_ + 1u);
                                        } else {
                                            phi_19880_ = _e4156_;
                                            phi_8262_ = vec4<f32>();
                                            phi_8265_ = vec4<f32>();
                                            phi_8267_ = vec4<f32>();
                                            phi_8269_ = vec4<f32>();
                                            phi_8271_ = vec4<f32>();
                                            phi_8273_ = vec4<f32>();
                                            phi_8275_ = vec4<f32>();
                                            phi_8277_ = vec4<f32>();
                                            phi_8279_ = vec4<f32>();
                                            phi_8281_ = vec4<f32>();
                                            phi_8283_ = vec4<f32>();
                                            phi_8285_ = u32();
                                        }
                                        let _e6267_ = phi_19880_;
                                        let _e6269_ = phi_8262_;
                                        let _e6271_ = phi_8265_;
                                        let _e6273_ = phi_8267_;
                                        let _e6275_ = phi_8269_;
                                        let _e6277_ = phi_8271_;
                                        let _e6279_ = phi_8273_;
                                        let _e6281_ = phi_8275_;
                                        let _e6283_ = phi_8277_;
                                        let _e6285_ = phi_8279_;
                                        let _e6287_ = phi_8281_;
                                        let _e6289_ = phi_8283_;
                                        let _e6291_ = phi_8285_;
                                        phi_19535_ = _e6267_;
                                        phi_8261_ = _e6269_;
                                        phi_8264_ = _e6271_;
                                        phi_8266_ = _e6273_;
                                        phi_8268_ = _e6275_;
                                        phi_8270_ = _e6277_;
                                        phi_8272_ = _e6279_;
                                        phi_8274_ = _e6281_;
                                        phi_8276_ = _e6283_;
                                        phi_8278_ = _e6285_;
                                        phi_8280_ = _e6287_;
                                        phi_8282_ = _e6289_;
                                        phi_8284_ = _e6291_;
                                        phi_19879_ = _e6267_;
                                        if !(_e4181_) {
                                            break;
                                        }
                                    }
                                    let _e6294_ = phi_19879_;
                                    if _e6294_ {
                                        break;
                                    }
                                    if (_e137_ == 2u) {
                                        if _e291_ {
                                            let _e6296_ = (_e299_ * _e286_);
                                            if (_e285_ == 0u) {
                                                if _e134_ {
                                                    let _e6653_ = bitcast<u32>(_e727_.x);
                                                    let _e6654_ = (_e6653_ & 2139095040u);
                                                    if (_e6654_ == 2139095040u) {
                                                        phi_12248_ = true;
                                                    } else {
                                                        phi_12248_ = (_e6654_ == 0u);
                                                    }
                                                    let _e6658_ = phi_12248_;
                                                    let _e6662_ = bitcast<u32>(_e727_.y);
                                                    let _e6663_ = (_e6662_ & 2139095040u);
                                                    if (_e6663_ == 2139095040u) {
                                                        phi_12265_ = true;
                                                    } else {
                                                        phi_12265_ = (_e6663_ == 0u);
                                                    }
                                                    let _e6667_ = phi_12265_;
                                                    let _e6671_ = bitcast<u32>(_e727_.z);
                                                    let _e6672_ = (_e6671_ & 2139095040u);
                                                    if (_e6672_ == 2139095040u) {
                                                        phi_12282_ = true;
                                                    } else {
                                                        phi_12282_ = (_e6672_ == 0u);
                                                    }
                                                    let _e6676_ = phi_12282_;
                                                    let _e6680_ = local_56_;
                                                    let _e6685_ = local_57_;
                                                    let _e6691_ = local_58_;
                                                    let _e6697_ = local_59_;
                                                    let _e6702_ = bitcast<u32>(((((_e6680_.x * _e243_.x) + (_e6685_.y * _e243_.y)) + (_e6691_.z * _e243_.z)) + (_e6697_.w * _e243_.w)));
                                                    let _e6703_ = (_e6702_ & 2139095040u);
                                                    if (_e6703_ == 2139095040u) {
                                                        phi_12313_ = true;
                                                    } else {
                                                        phi_12313_ = (_e6703_ == 0u);
                                                    }
                                                    let _e6707_ = phi_12313_;
                                                    let _e6721_ = bitcast<u32>(((((_e6680_.x * _e257_.x) + (_e6685_.y * _e257_.y)) + (_e6691_.z * _e257_.z)) + (_e6697_.w * _e257_.w)));
                                                    let _e6722_ = (_e6721_ & 2139095040u);
                                                    if (_e6722_ == 2139095040u) {
                                                        phi_12344_ = true;
                                                    } else {
                                                        phi_12344_ = (_e6722_ == 0u);
                                                    }
                                                    let _e6726_ = phi_12344_;
                                                    let _e6740_ = bitcast<u32>(((((_e6680_.x * _e271_.x) + (_e6685_.y * _e271_.y)) + (_e6691_.z * _e271_.z)) + (_e6697_.w * _e271_.w)));
                                                    let _e6741_ = (_e6740_ & 2139095040u);
                                                    if (_e6741_ == 2139095040u) {
                                                        phi_12375_ = true;
                                                    } else {
                                                        phi_12375_ = (_e6741_ == 0u);
                                                    }
                                                    let _e6745_ = phi_12375_;
                                                    let _e6750_ = local_60_;
                                                    let _e6753_ = local_61_;
                                                    let _e6756_ = local_62_;
                                                    phi_12731_ = type_25_(vec4<f32>(bitcast<f32>(select(_e6702_, 0u, _e6707_)), bitcast<f32>(select(_e6721_, 0u, _e6726_)), bitcast<f32>(select(_e6740_, 0u, _e6745_)), 0f), vec4<f32>(0f, 0f, 0f, 0f), (_e6750_ * bitcast<f32>(select(_e6653_, 0u, _e6658_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6753_ * bitcast<f32>(select(_e6662_, 0u, _e6667_))), vec4<f32>(0f, 0f, 0f, 0f), (_e6756_ * bitcast<f32>(select(_e6671_, 0u, _e6676_))), vec4<f32>(0f, 0f, 0f, 0f));
                                                } else {
                                                    let _e6396_ = bitcast<u32>(_e727_.x);
                                                    let _e6397_ = (_e6396_ & 2139095040u);
                                                    if (_e6397_ == 2139095040u) {
                                                        phi_12397_ = true;
                                                    } else {
                                                        phi_12397_ = (_e6397_ == 0u);
                                                    }
                                                    let _e6401_ = phi_12397_;
                                                    let _e6403_ = bitcast<f32>(select(_e6396_, 0u, _e6401_));
                                                    let _e6405_ = bitcast<u32>(_e727_.y);
                                                    let _e6406_ = (_e6405_ & 2139095040u);
                                                    if (_e6406_ == 2139095040u) {
                                                        phi_12414_ = true;
                                                    } else {
                                                        phi_12414_ = (_e6406_ == 0u);
                                                    }
                                                    let _e6410_ = phi_12414_;
                                                    let _e6412_ = bitcast<f32>(select(_e6405_, 0u, _e6410_));
                                                    let _e6414_ = bitcast<u32>(_e727_.z);
                                                    let _e6415_ = (_e6414_ & 2139095040u);
                                                    if (_e6415_ == 2139095040u) {
                                                        phi_12431_ = true;
                                                    } else {
                                                        phi_12431_ = (_e6415_ == 0u);
                                                    }
                                                    let _e6419_ = phi_12431_;
                                                    let _e6421_ = bitcast<f32>(select(_e6414_, 0u, _e6419_));
                                                    let _e6423_ = bitcast<u32>(_e727_.w);
                                                    let _e6424_ = (_e6423_ & 2139095040u);
                                                    if (_e6424_ == 2139095040u) {
                                                        phi_12448_ = true;
                                                    } else {
                                                        phi_12448_ = (_e6424_ == 0u);
                                                    }
                                                    let _e6428_ = phi_12448_;
                                                    let _e6430_ = bitcast<f32>(select(_e6423_, 0u, _e6428_));
                                                    let _e6432_ = bitcast<u32>(_e725_.x);
                                                    let _e6433_ = (_e6432_ & 2139095040u);
                                                    if (_e6433_ == 2139095040u) {
                                                        phi_12465_ = true;
                                                    } else {
                                                        phi_12465_ = (_e6433_ == 0u);
                                                    }
                                                    let _e6437_ = phi_12465_;
                                                    let _e6439_ = bitcast<f32>(select(_e6432_, 0u, _e6437_));
                                                    let _e6441_ = bitcast<u32>(_e725_.y);
                                                    let _e6442_ = (_e6441_ & 2139095040u);
                                                    if (_e6442_ == 2139095040u) {
                                                        phi_12482_ = true;
                                                    } else {
                                                        phi_12482_ = (_e6442_ == 0u);
                                                    }
                                                    let _e6446_ = phi_12482_;
                                                    let _e6448_ = bitcast<f32>(select(_e6441_, 0u, _e6446_));
                                                    let _e6450_ = (0.5f * (_e6403_ + _e6412_));
                                                    let _e6452_ = (0.5f * (_e6403_ - _e6412_));
                                                    let _e6454_ = (0.5f * (_e6421_ + _e6430_));
                                                    let _e6456_ = (0.5f * (_e6421_ - _e6430_));
                                                    let _e6458_ = (0.5f * (_e6439_ + _e6448_));
                                                    let _e6460_ = (0.5f * (_e6439_ - _e6448_));
                                                    let _e6462_ = local_48_;
                                                    let _e6465_ = local_49_;
                                                    let _e6467_ = (_e6462_.x + _e6465_.x);
                                                    let _e6469_ = local_50_;
                                                    let _e6472_ = local_51_;
                                                    let _e6474_ = (_e6469_.y + _e6472_.y);
                                                    let _e6476_ = local_52_;
                                                    let _e6479_ = local_53_;
                                                    let _e6481_ = (_e6476_.z + _e6479_.z);
                                                    let _e6483_ = local_54_;
                                                    let _e6486_ = local_55_;
                                                    let _e6488_ = (_e6483_.w + _e6486_.w);
                                                    let _e6489_ = (_e6462_.x - _e6465_.x);
                                                    let _e6490_ = (_e6469_.y - _e6472_.y);
                                                    let _e6491_ = (_e6476_.z - _e6479_.z);
                                                    let _e6492_ = (_e6483_.w - _e6486_.w);
                                                    let _e6503_ = ((((_e6467_ * _e243_.x) + (_e6474_ * _e243_.y)) + (_e6481_ * _e243_.z)) + (_e6488_ * _e243_.w));
                                                    let _e6514_ = ((((_e6489_ * _e250_.x) + (_e6490_ * _e250_.y)) + (_e6491_ * _e250_.z)) + (_e6492_ * _e250_.w));
                                                    let _e6525_ = ((((_e6467_ * _e257_.x) + (_e6474_ * _e257_.y)) + (_e6481_ * _e257_.z)) + (_e6488_ * _e257_.w));
                                                    let _e6536_ = ((((_e6489_ * _e264_.x) + (_e6490_ * _e264_.y)) + (_e6491_ * _e264_.z)) + (_e6492_ * _e264_.w));
                                                    let _e6547_ = ((((_e6467_ * _e271_.x) + (_e6474_ * _e271_.y)) + (_e6481_ * _e271_.z)) + (_e6488_ * _e271_.w));
                                                    let _e6558_ = ((((_e6489_ * _e278_.x) + (_e6490_ * _e278_.y)) + (_e6491_ * _e278_.z)) + (_e6492_ * _e278_.w));
                                                    let _e6561_ = bitcast<u32>((0.5f * (_e6503_ + _e6514_)));
                                                    let _e6562_ = (_e6561_ & 2139095040u);
                                                    if (_e6562_ == 2139095040u) {
                                                        phi_12602_ = true;
                                                    } else {
                                                        phi_12602_ = (_e6562_ == 0u);
                                                    }
                                                    let _e6566_ = phi_12602_;
                                                    let _e6571_ = bitcast<u32>((0.5f * (_e6503_ - _e6514_)));
                                                    let _e6572_ = (_e6571_ & 2139095040u);
                                                    if (_e6572_ == 2139095040u) {
                                                        phi_12620_ = true;
                                                    } else {
                                                        phi_12620_ = (_e6572_ == 0u);
                                                    }
                                                    let _e6576_ = phi_12620_;
                                                    let _e6581_ = bitcast<u32>((0.5f * (_e6525_ + _e6536_)));
                                                    let _e6582_ = (_e6581_ & 2139095040u);
                                                    if (_e6582_ == 2139095040u) {
                                                        phi_12638_ = true;
                                                    } else {
                                                        phi_12638_ = (_e6582_ == 0u);
                                                    }
                                                    let _e6586_ = phi_12638_;
                                                    let _e6591_ = bitcast<u32>((0.5f * (_e6525_ - _e6536_)));
                                                    let _e6592_ = (_e6591_ & 2139095040u);
                                                    if (_e6592_ == 2139095040u) {
                                                        phi_12656_ = true;
                                                    } else {
                                                        phi_12656_ = (_e6592_ == 0u);
                                                    }
                                                    let _e6596_ = phi_12656_;
                                                    let _e6602_ = bitcast<u32>((0.5f * (_e6547_ + _e6558_)));
                                                    let _e6603_ = (_e6602_ & 2139095040u);
                                                    if (_e6603_ == 2139095040u) {
                                                        phi_12675_ = true;
                                                    } else {
                                                        phi_12675_ = (_e6603_ == 0u);
                                                    }
                                                    let _e6607_ = phi_12675_;
                                                    let _e6612_ = bitcast<u32>((0.5f * (_e6547_ - _e6558_)));
                                                    let _e6613_ = (_e6612_ & 2139095040u);
                                                    if (_e6613_ == 2139095040u) {
                                                        phi_12693_ = true;
                                                    } else {
                                                        phi_12693_ = (_e6613_ == 0u);
                                                    }
                                                    let _e6617_ = phi_12693_;
                                                    phi_12731_ = type_25_(vec4<f32>(bitcast<f32>(select(_e6561_, 0u, _e6566_)), bitcast<f32>(select(_e6571_, 0u, _e6576_)), bitcast<f32>(select(_e6581_, 0u, _e6586_)), bitcast<f32>(select(_e6591_, 0u, _e6596_))), vec4<f32>(bitcast<f32>(select(_e6602_, 0u, _e6607_)), bitcast<f32>(select(_e6612_, 0u, _e6617_)), 0f, 0f), vec4<f32>((_e6467_ * _e6450_), (_e6474_ * _e6450_), (_e6481_ * _e6450_), (_e6488_ * _e6450_)), vec4<f32>((_e6489_ * _e6452_), (_e6490_ * _e6452_), (_e6491_ * _e6452_), (_e6492_ * _e6452_)), vec4<f32>((_e6467_ * _e6454_), (_e6474_ * _e6454_), (_e6481_ * _e6454_), (_e6488_ * _e6454_)), vec4<f32>((_e6489_ * _e6456_), (_e6490_ * _e6456_), (_e6491_ * _e6456_), (_e6492_ * _e6456_)), vec4<f32>((_e6467_ * _e6458_), (_e6474_ * _e6458_), (_e6481_ * _e6458_), (_e6488_ * _e6458_)), vec4<f32>((_e6489_ * _e6460_), (_e6490_ * _e6460_), (_e6491_ * _e6460_), (_e6492_ * _e6460_)));
                                                }
                                                let _e6760_ = phi_12731_;
                                                let _e6768_ = (_e6296_ < _e102_);
                                                if _e6768_ {
                                                    if _e6768_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6296_] = _e6760_.member;
                                                }
                                                if _e134_ {
                                                } else {
                                                    let _e6771_ = (_e6296_ + 1u);
                                                    let _e6773_ = (_e6771_ < _e102_);
                                                    if _e6773_ {
                                                        if _e6773_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6771_] = _e6760_.member_1_;
                                                    }
                                                }
                                                phi_12926_ = _e6760_.member_7_;
                                                phi_12927_ = _e6760_.member_6_;
                                                phi_12928_ = _e6760_.member_5_;
                                                phi_12929_ = _e6760_.member_4_;
                                                phi_12930_ = _e6760_.member_3_;
                                                phi_12931_ = _e6760_.member_2_;
                                            } else {
                                                let _e6299_ = local_40_;
                                                let _e6301_ = bitcast<u32>(_e6299_.x);
                                                let _e6302_ = (_e6301_ & 2139095040u);
                                                if (_e6302_ == 2139095040u) {
                                                    phi_12775_ = true;
                                                } else {
                                                    phi_12775_ = (_e6302_ == 0u);
                                                }
                                                let _e6306_ = phi_12775_;
                                                let _e6310_ = local_41_;
                                                let _e6312_ = bitcast<u32>(_e6310_.y);
                                                let _e6313_ = (_e6312_ & 2139095040u);
                                                if (_e6313_ == 2139095040u) {
                                                    phi_12792_ = true;
                                                } else {
                                                    phi_12792_ = (_e6313_ == 0u);
                                                }
                                                let _e6317_ = phi_12792_;
                                                let _e6321_ = local_42_;
                                                let _e6323_ = bitcast<u32>(_e6321_.z);
                                                let _e6324_ = (_e6323_ & 2139095040u);
                                                if (_e6324_ == 2139095040u) {
                                                    phi_12809_ = true;
                                                } else {
                                                    phi_12809_ = (_e6324_ == 0u);
                                                }
                                                let _e6328_ = phi_12809_;
                                                let _e6332_ = local_43_;
                                                let _e6334_ = bitcast<u32>(_e6332_.w);
                                                let _e6335_ = (_e6334_ & 2139095040u);
                                                if (_e6335_ == 2139095040u) {
                                                    phi_12826_ = true;
                                                } else {
                                                    phi_12826_ = (_e6335_ == 0u);
                                                }
                                                let _e6339_ = phi_12826_;
                                                let _e6343_ = (_e6296_ < _e102_);
                                                if _e6343_ {
                                                    if _e6343_ {
                                                    } else {
                                                        break;
                                                    }
                                                    downstream_adjs.member[_e6296_] = vec4<f32>(bitcast<f32>(select(_e6301_, 0u, _e6306_)), bitcast<f32>(select(_e6312_, 0u, _e6317_)), bitcast<f32>(select(_e6323_, 0u, _e6328_)), bitcast<f32>(select(_e6334_, 0u, _e6339_)));
                                                }
                                                if _e134_ {
                                                } else {
                                                    let _e6346_ = (_e6296_ + 1u);
                                                    let _e6348_ = local_44_;
                                                    let _e6350_ = bitcast<u32>(_e6348_.x);
                                                    let _e6351_ = (_e6350_ & 2139095040u);
                                                    if (_e6351_ == 2139095040u) {
                                                        phi_12858_ = true;
                                                    } else {
                                                        phi_12858_ = (_e6351_ == 0u);
                                                    }
                                                    let _e6355_ = phi_12858_;
                                                    let _e6359_ = local_45_;
                                                    let _e6361_ = bitcast<u32>(_e6359_.y);
                                                    let _e6362_ = (_e6361_ & 2139095040u);
                                                    if (_e6362_ == 2139095040u) {
                                                        phi_12875_ = true;
                                                    } else {
                                                        phi_12875_ = (_e6362_ == 0u);
                                                    }
                                                    let _e6366_ = phi_12875_;
                                                    let _e6370_ = local_46_;
                                                    let _e6372_ = bitcast<u32>(_e6370_.z);
                                                    let _e6373_ = (_e6372_ & 2139095040u);
                                                    if (_e6373_ == 2139095040u) {
                                                        phi_12892_ = true;
                                                    } else {
                                                        phi_12892_ = (_e6373_ == 0u);
                                                    }
                                                    let _e6377_ = phi_12892_;
                                                    let _e6381_ = local_47_;
                                                    let _e6383_ = bitcast<u32>(_e6381_.w);
                                                    let _e6384_ = (_e6383_ & 2139095040u);
                                                    if (_e6384_ == 2139095040u) {
                                                        phi_12909_ = true;
                                                    } else {
                                                        phi_12909_ = (_e6384_ == 0u);
                                                    }
                                                    let _e6388_ = phi_12909_;
                                                    let _e6392_ = (_e6346_ < _e102_);
                                                    if _e6392_ {
                                                        if _e6392_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6346_] = vec4<f32>(bitcast<f32>(select(_e6350_, 0u, _e6355_)), bitcast<f32>(select(_e6361_, 0u, _e6366_)), bitcast<f32>(select(_e6372_, 0u, _e6377_)), bitcast<f32>(select(_e6383_, 0u, _e6388_)));
                                                    }
                                                }
                                                phi_12926_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12927_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12928_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12929_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12930_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                phi_12931_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e6777_ = phi_12926_;
                                            let _e6779_ = phi_12927_;
                                            let _e6781_ = phi_12928_;
                                            let _e6783_ = phi_12929_;
                                            let _e6785_ = phi_12930_;
                                            let _e6787_ = phi_12931_;
                                            if _e282_ {
                                                let _e6790_ = ((_e300_ * _e286_) + (_e299_ * _e287_));
                                                if _e134_ {
                                                    let _e6987_ = local_79_;
                                                    let _e6989_ = bitcast<u32>(_e6987_.x);
                                                    let _e6990_ = (_e6989_ & 2139095040u);
                                                    if (_e6990_ == 2139095040u) {
                                                        phi_12952_ = true;
                                                    } else {
                                                        phi_12952_ = (_e6990_ == 0u);
                                                    }
                                                    let _e6994_ = phi_12952_;
                                                    let _e6998_ = local_80_;
                                                    let _e7000_ = bitcast<u32>(_e6998_.y);
                                                    let _e7001_ = (_e7000_ & 2139095040u);
                                                    if (_e7001_ == 2139095040u) {
                                                        phi_12969_ = true;
                                                    } else {
                                                        phi_12969_ = (_e7001_ == 0u);
                                                    }
                                                    let _e7005_ = phi_12969_;
                                                    let _e7009_ = local_81_;
                                                    let _e7011_ = bitcast<u32>(_e7009_.z);
                                                    let _e7012_ = (_e7011_ & 2139095040u);
                                                    if (_e7012_ == 2139095040u) {
                                                        phi_12986_ = true;
                                                    } else {
                                                        phi_12986_ = (_e7012_ == 0u);
                                                    }
                                                    let _e7016_ = phi_12986_;
                                                    let _e7020_ = local_82_;
                                                    let _e7022_ = bitcast<u32>(_e7020_.w);
                                                    let _e7023_ = (_e7022_ & 2139095040u);
                                                    if (_e7023_ == 2139095040u) {
                                                        phi_13003_ = true;
                                                    } else {
                                                        phi_13003_ = (_e7023_ == 0u);
                                                    }
                                                    let _e7027_ = phi_13003_;
                                                    let _e7031_ = (_e6790_ < _e102_);
                                                    if _e7031_ {
                                                        if _e7031_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6790_] = vec4<f32>(bitcast<f32>(select(_e6989_, 0u, _e6994_)), bitcast<f32>(select(_e7000_, 0u, _e7005_)), bitcast<f32>(select(_e7011_, 0u, _e7016_)), bitcast<f32>(select(_e7022_, 0u, _e7027_)));
                                                    }
                                                    let _e7034_ = (_e6790_ + 1u);
                                                    let _e7036_ = local_83_;
                                                    let _e7038_ = bitcast<u32>(_e7036_.x);
                                                    let _e7039_ = (_e7038_ & 2139095040u);
                                                    if (_e7039_ == 2139095040u) {
                                                        phi_13032_ = true;
                                                    } else {
                                                        phi_13032_ = (_e7039_ == 0u);
                                                    }
                                                    let _e7043_ = phi_13032_;
                                                    let _e7047_ = local_84_;
                                                    let _e7049_ = bitcast<u32>(_e7047_.y);
                                                    let _e7050_ = (_e7049_ & 2139095040u);
                                                    if (_e7050_ == 2139095040u) {
                                                        phi_13049_ = true;
                                                    } else {
                                                        phi_13049_ = (_e7050_ == 0u);
                                                    }
                                                    let _e7054_ = phi_13049_;
                                                    let _e7058_ = local_85_;
                                                    let _e7060_ = bitcast<u32>(_e7058_.z);
                                                    let _e7061_ = (_e7060_ & 2139095040u);
                                                    if (_e7061_ == 2139095040u) {
                                                        phi_13066_ = true;
                                                    } else {
                                                        phi_13066_ = (_e7061_ == 0u);
                                                    }
                                                    let _e7065_ = phi_13066_;
                                                    let _e7069_ = local_86_;
                                                    let _e7071_ = bitcast<u32>(_e7069_.w);
                                                    let _e7072_ = (_e7071_ & 2139095040u);
                                                    if (_e7072_ == 2139095040u) {
                                                        phi_13083_ = true;
                                                    } else {
                                                        phi_13083_ = (_e7072_ == 0u);
                                                    }
                                                    let _e7076_ = phi_13083_;
                                                    let _e7080_ = (_e7034_ < _e102_);
                                                    if _e7080_ {
                                                        if _e7080_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e7034_] = vec4<f32>(bitcast<f32>(select(_e7038_, 0u, _e7043_)), bitcast<f32>(select(_e7049_, 0u, _e7054_)), bitcast<f32>(select(_e7060_, 0u, _e7065_)), bitcast<f32>(select(_e7071_, 0u, _e7076_)));
                                                    }
                                                } else {
                                                    let _e6792_ = local_63_;
                                                    let _e6794_ = bitcast<u32>(_e6792_.x);
                                                    let _e6795_ = (_e6794_ & 2139095040u);
                                                    if (_e6795_ == 2139095040u) {
                                                        phi_13111_ = true;
                                                    } else {
                                                        phi_13111_ = (_e6795_ == 0u);
                                                    }
                                                    let _e6799_ = phi_13111_;
                                                    let _e6803_ = local_64_;
                                                    let _e6805_ = bitcast<u32>(_e6803_.y);
                                                    let _e6806_ = (_e6805_ & 2139095040u);
                                                    if (_e6806_ == 2139095040u) {
                                                        phi_13128_ = true;
                                                    } else {
                                                        phi_13128_ = (_e6806_ == 0u);
                                                    }
                                                    let _e6810_ = phi_13128_;
                                                    let _e6814_ = local_65_;
                                                    let _e6816_ = bitcast<u32>(_e6814_.z);
                                                    let _e6817_ = (_e6816_ & 2139095040u);
                                                    if (_e6817_ == 2139095040u) {
                                                        phi_13145_ = true;
                                                    } else {
                                                        phi_13145_ = (_e6817_ == 0u);
                                                    }
                                                    let _e6821_ = phi_13145_;
                                                    let _e6825_ = local_66_;
                                                    let _e6827_ = bitcast<u32>(_e6825_.w);
                                                    let _e6828_ = (_e6827_ & 2139095040u);
                                                    if (_e6828_ == 2139095040u) {
                                                        phi_13162_ = true;
                                                    } else {
                                                        phi_13162_ = (_e6828_ == 0u);
                                                    }
                                                    let _e6832_ = phi_13162_;
                                                    let _e6836_ = (_e6790_ < _e102_);
                                                    if _e6836_ {
                                                        if _e6836_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6790_] = vec4<f32>(bitcast<f32>(select(_e6794_, 0u, _e6799_)), bitcast<f32>(select(_e6805_, 0u, _e6810_)), bitcast<f32>(select(_e6816_, 0u, _e6821_)), bitcast<f32>(select(_e6827_, 0u, _e6832_)));
                                                    }
                                                    let _e6839_ = (_e6790_ + 1u);
                                                    let _e6841_ = local_67_;
                                                    let _e6843_ = bitcast<u32>(_e6841_.x);
                                                    let _e6844_ = (_e6843_ & 2139095040u);
                                                    if (_e6844_ == 2139095040u) {
                                                        phi_13191_ = true;
                                                    } else {
                                                        phi_13191_ = (_e6844_ == 0u);
                                                    }
                                                    let _e6848_ = phi_13191_;
                                                    let _e6852_ = local_68_;
                                                    let _e6854_ = bitcast<u32>(_e6852_.y);
                                                    let _e6855_ = (_e6854_ & 2139095040u);
                                                    if (_e6855_ == 2139095040u) {
                                                        phi_13208_ = true;
                                                    } else {
                                                        phi_13208_ = (_e6855_ == 0u);
                                                    }
                                                    let _e6859_ = phi_13208_;
                                                    let _e6863_ = local_69_;
                                                    let _e6865_ = bitcast<u32>(_e6863_.z);
                                                    let _e6866_ = (_e6865_ & 2139095040u);
                                                    if (_e6866_ == 2139095040u) {
                                                        phi_13225_ = true;
                                                    } else {
                                                        phi_13225_ = (_e6866_ == 0u);
                                                    }
                                                    let _e6870_ = phi_13225_;
                                                    let _e6874_ = local_70_;
                                                    let _e6876_ = bitcast<u32>(_e6874_.w);
                                                    let _e6877_ = (_e6876_ & 2139095040u);
                                                    if (_e6877_ == 2139095040u) {
                                                        phi_13242_ = true;
                                                    } else {
                                                        phi_13242_ = (_e6877_ == 0u);
                                                    }
                                                    let _e6881_ = phi_13242_;
                                                    let _e6885_ = (_e6839_ < _e102_);
                                                    if _e6885_ {
                                                        if _e6885_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6839_] = vec4<f32>(bitcast<f32>(select(_e6843_, 0u, _e6848_)), bitcast<f32>(select(_e6854_, 0u, _e6859_)), bitcast<f32>(select(_e6865_, 0u, _e6870_)), bitcast<f32>(select(_e6876_, 0u, _e6881_)));
                                                    }
                                                    let _e6888_ = (_e6790_ + 2u);
                                                    let _e6890_ = local_71_;
                                                    let _e6892_ = bitcast<u32>(_e6890_.x);
                                                    let _e6893_ = (_e6892_ & 2139095040u);
                                                    if (_e6893_ == 2139095040u) {
                                                        phi_13271_ = true;
                                                    } else {
                                                        phi_13271_ = (_e6893_ == 0u);
                                                    }
                                                    let _e6897_ = phi_13271_;
                                                    let _e6901_ = local_72_;
                                                    let _e6903_ = bitcast<u32>(_e6901_.y);
                                                    let _e6904_ = (_e6903_ & 2139095040u);
                                                    if (_e6904_ == 2139095040u) {
                                                        phi_13288_ = true;
                                                    } else {
                                                        phi_13288_ = (_e6904_ == 0u);
                                                    }
                                                    let _e6908_ = phi_13288_;
                                                    let _e6912_ = local_73_;
                                                    let _e6914_ = bitcast<u32>(_e6912_.z);
                                                    let _e6915_ = (_e6914_ & 2139095040u);
                                                    if (_e6915_ == 2139095040u) {
                                                        phi_13305_ = true;
                                                    } else {
                                                        phi_13305_ = (_e6915_ == 0u);
                                                    }
                                                    let _e6919_ = phi_13305_;
                                                    let _e6923_ = local_74_;
                                                    let _e6925_ = bitcast<u32>(_e6923_.w);
                                                    let _e6926_ = (_e6925_ & 2139095040u);
                                                    if (_e6926_ == 2139095040u) {
                                                        phi_13322_ = true;
                                                    } else {
                                                        phi_13322_ = (_e6926_ == 0u);
                                                    }
                                                    let _e6930_ = phi_13322_;
                                                    let _e6934_ = (_e6888_ < _e102_);
                                                    if _e6934_ {
                                                        if _e6934_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6888_] = vec4<f32>(bitcast<f32>(select(_e6892_, 0u, _e6897_)), bitcast<f32>(select(_e6903_, 0u, _e6908_)), bitcast<f32>(select(_e6914_, 0u, _e6919_)), bitcast<f32>(select(_e6925_, 0u, _e6930_)));
                                                    }
                                                    let _e6937_ = (_e6790_ + 3u);
                                                    let _e6939_ = local_75_;
                                                    let _e6941_ = bitcast<u32>(_e6939_.x);
                                                    let _e6942_ = (_e6941_ & 2139095040u);
                                                    if (_e6942_ == 2139095040u) {
                                                        phi_13351_ = true;
                                                    } else {
                                                        phi_13351_ = (_e6942_ == 0u);
                                                    }
                                                    let _e6946_ = phi_13351_;
                                                    let _e6950_ = local_76_;
                                                    let _e6952_ = bitcast<u32>(_e6950_.y);
                                                    let _e6953_ = (_e6952_ & 2139095040u);
                                                    if (_e6953_ == 2139095040u) {
                                                        phi_13368_ = true;
                                                    } else {
                                                        phi_13368_ = (_e6953_ == 0u);
                                                    }
                                                    let _e6957_ = phi_13368_;
                                                    let _e6961_ = local_77_;
                                                    let _e6963_ = bitcast<u32>(_e6961_.z);
                                                    let _e6964_ = (_e6963_ & 2139095040u);
                                                    if (_e6964_ == 2139095040u) {
                                                        phi_13385_ = true;
                                                    } else {
                                                        phi_13385_ = (_e6964_ == 0u);
                                                    }
                                                    let _e6968_ = phi_13385_;
                                                    let _e6972_ = local_78_;
                                                    let _e6974_ = bitcast<u32>(_e6972_.w);
                                                    let _e6975_ = (_e6974_ & 2139095040u);
                                                    if (_e6975_ == 2139095040u) {
                                                        phi_13402_ = true;
                                                    } else {
                                                        phi_13402_ = (_e6975_ == 0u);
                                                    }
                                                    let _e6979_ = phi_13402_;
                                                    let _e6983_ = (_e6937_ < _e102_);
                                                    if _e6983_ {
                                                        if _e6983_ {
                                                        } else {
                                                            break;
                                                        }
                                                        downstream_adjs.member[_e6937_] = vec4<f32>(bitcast<f32>(select(_e6941_, 0u, _e6946_)), bitcast<f32>(select(_e6952_, 0u, _e6957_)), bitcast<f32>(select(_e6963_, 0u, _e6968_)), bitcast<f32>(select(_e6974_, 0u, _e6979_)));
                                                    }
                                                }
                                            }
                                            phi_13419_ = _e6777_;
                                            phi_13420_ = _e6779_;
                                            phi_13421_ = _e6781_;
                                            phi_13422_ = _e6783_;
                                            phi_13423_ = _e6785_;
                                            phi_13424_ = _e6787_;
                                        } else {
                                            phi_13419_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13420_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13421_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13422_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13423_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_13424_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7084_ = phi_13419_;
                                        let _e7086_ = phi_13420_;
                                        let _e7088_ = phi_13421_;
                                        let _e7090_ = phi_13422_;
                                        let _e7092_ = phi_13423_;
                                        let _e7094_ = phi_13424_;
                                        let _e7097_ = (((_e128_ * _e122_) + _e143_) * 20u);
                                        let _e7099_ = local_87_;
                                        let _e7102_ = local_88_;
                                        let _e7105_ = local_89_;
                                        let _e7108_ = local_90_;
                                        let _e7110_ = (_e108_ & 255u);
                                        let _e7111_ = bitcast<u32>(_e7099_.x);
                                        let _e7112_ = (_e7111_ & 2139095040u);
                                        if (_e7112_ == 2139095040u) {
                                            phi_13444_ = true;
                                        } else {
                                            phi_13444_ = (_e7112_ == 0u);
                                        }
                                        let _e7116_ = phi_13444_;
                                        let _e7119_ = bitcast<u32>(_e7102_.y);
                                        let _e7120_ = (_e7119_ & 2139095040u);
                                        if (_e7120_ == 2139095040u) {
                                            phi_13460_ = true;
                                        } else {
                                            phi_13460_ = (_e7120_ == 0u);
                                        }
                                        let _e7124_ = phi_13460_;
                                        let _e7127_ = bitcast<u32>(_e7105_.z);
                                        let _e7128_ = (_e7127_ & 2139095040u);
                                        if (_e7128_ == 2139095040u) {
                                            phi_13476_ = true;
                                        } else {
                                            phi_13476_ = (_e7128_ == 0u);
                                        }
                                        let _e7132_ = phi_13476_;
                                        let _e7135_ = bitcast<u32>(_e7108_.w);
                                        let _e7136_ = (_e7135_ & 2139095040u);
                                        if (_e7136_ == 2139095040u) {
                                            phi_13492_ = true;
                                        } else {
                                            phi_13492_ = (_e7136_ == 0u);
                                        }
                                        let _e7140_ = phi_13492_;
                                        let _e11840 = subgroupAdd(bitcast<f32>(select(_e7111_, 0u, _e7116_)));
                                        let _e11844 = subgroupAdd(bitcast<f32>(select(_e7119_, 0u, _e7124_)));
                                        let _e11848 = subgroupAdd(bitcast<f32>(select(_e7127_, 0u, _e7132_)));
                                        let _e11852 = subgroupAdd(bitcast<f32>(select(_e7135_, 0u, _e7140_)));
                                        let _e7147_ = (_e90_ == 0u);
                                        if _e7147_ {
                                            phi_13507_ = array<f32, 4>(_e11840, _e11844, _e11848, _e11852);
                                        } else {
                                            phi_13507_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7150_ = phi_13507_;
                                        let _e7152_ = (_e7110_ < 1024u);
                                        if _e7152_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7110_] = _e7150_[0];
                                        let _e7155_ = (256u + _e7110_);
                                        let _e7156_ = (_e7155_ < 1024u);
                                        if _e7156_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7155_] = _e7150_[1];
                                        let _e7159_ = (512u + _e7110_);
                                        let _e7160_ = (_e7159_ < 1024u);
                                        if _e7160_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7159_] = _e7150_[2];
                                        let _e7163_ = (768u + _e7110_);
                                        let _e7164_ = (_e7163_ < 1024u);
                                        if _e7164_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7163_] = _e7150_[3];
                                        workgroupBarrier();
                                        phi_13540_ = 128u;
                                        loop {
                                            let _e7167_ = phi_13540_;
                                            let _e7168_ = (_e7167_ > 0u);
                                            if _e7168_ {
                                                if (_e7110_ < _e7167_) {
                                                    let _e7170_ = (_e7110_ + _e7167_);
                                                    if (_e7170_ < 1024u) {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7173_ = scan_scratch[_e7170_];
                                                    if _e7152_ {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7174_ = scan_scratch[_e7110_];
                                                    scan_scratch[_e7110_] = (_e7174_ + _e7173_);
                                                    let _e7176_ = (256u + _e7170_);
                                                    if (_e7176_ < 1024u) {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7179_ = scan_scratch[_e7176_];
                                                    if _e7156_ {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7180_ = scan_scratch[_e7155_];
                                                    scan_scratch[_e7155_] = (_e7180_ + _e7179_);
                                                    let _e7182_ = (512u + _e7170_);
                                                    if (_e7182_ < 1024u) {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7185_ = scan_scratch[_e7182_];
                                                    if _e7160_ {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7186_ = scan_scratch[_e7159_];
                                                    scan_scratch[_e7159_] = (_e7186_ + _e7185_);
                                                    let _e7188_ = (768u + _e7170_);
                                                    if (_e7188_ < 1024u) {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7191_ = scan_scratch[_e7188_];
                                                    if _e7164_ {
                                                    } else {
                                                        phi_19908_ = true;
                                                        break;
                                                    }
                                                    let _e7192_ = scan_scratch[_e7163_];
                                                    scan_scratch[_e7163_] = (_e7192_ + _e7191_);
                                                }
                                                workgroupBarrier();
                                                phi_13541_ = (_e7167_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_13541_ = u32();
                                            }
                                            let _e7197_ = phi_13541_;
                                            phi_13540_ = _e7197_;
                                            phi_19908_ = _e6294_;
                                            if !(_e7168_) {
                                                break;
                                            }
                                        }
                                        let _e7200_ = phi_19908_;
                                        if _e7200_ {
                                            break;
                                        }
                                        let _e7202_ = scan_scratch[0];
                                        let _e7203_ = bitcast<u32>(_e7202_);
                                        let _e7204_ = (_e7203_ & 2139095040u);
                                        if (_e7204_ == 2139095040u) {
                                            phi_13641_ = true;
                                        } else {
                                            phi_13641_ = (_e7204_ == 0u);
                                        }
                                        let _e7208_ = phi_13641_;
                                        let _e7212_ = scan_scratch[256];
                                        let _e7213_ = bitcast<u32>(_e7212_);
                                        let _e7214_ = (_e7213_ & 2139095040u);
                                        if (_e7214_ == 2139095040u) {
                                            phi_13659_ = true;
                                        } else {
                                            phi_13659_ = (_e7214_ == 0u);
                                        }
                                        let _e7218_ = phi_13659_;
                                        let _e7222_ = scan_scratch[512];
                                        let _e7223_ = bitcast<u32>(_e7222_);
                                        let _e7224_ = (_e7223_ & 2139095040u);
                                        if (_e7224_ == 2139095040u) {
                                            phi_13677_ = true;
                                        } else {
                                            phi_13677_ = (_e7224_ == 0u);
                                        }
                                        let _e7228_ = phi_13677_;
                                        let _e7232_ = scan_scratch[768];
                                        let _e7233_ = bitcast<u32>(_e7232_);
                                        let _e7234_ = (_e7233_ & 2139095040u);
                                        if (_e7234_ == 2139095040u) {
                                            phi_13695_ = true;
                                        } else {
                                            phi_13695_ = (_e7234_ == 0u);
                                        }
                                        let _e7238_ = phi_13695_;
                                        workgroupBarrier();
                                        let _e7241_ = (_e108_ == 0u);
                                        if _e7241_ {
                                            let _e7243_ = (_e7097_ < _e104_);
                                            if _e7243_ {
                                                if _e7243_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7097_] = vec4<f32>(bitcast<f32>(select(_e7203_, 0u, _e7208_)), bitcast<f32>(select(_e7213_, 0u, _e7218_)), bitcast<f32>(select(_e7223_, 0u, _e7228_)), bitcast<f32>(select(_e7233_, 0u, _e7238_)));
                                            }
                                        }
                                        let _e7246_ = (_e7097_ + 1u);
                                        let _e7248_ = local_91_;
                                        let _e7251_ = local_92_;
                                        let _e7254_ = local_93_;
                                        let _e7257_ = local_94_;
                                        let _e7259_ = bitcast<u32>(_e7248_.x);
                                        let _e7260_ = (_e7259_ & 2139095040u);
                                        if (_e7260_ == 2139095040u) {
                                            phi_13732_ = true;
                                        } else {
                                            phi_13732_ = (_e7260_ == 0u);
                                        }
                                        let _e7264_ = phi_13732_;
                                        let _e7267_ = bitcast<u32>(_e7251_.y);
                                        let _e7268_ = (_e7267_ & 2139095040u);
                                        if (_e7268_ == 2139095040u) {
                                            phi_13748_ = true;
                                        } else {
                                            phi_13748_ = (_e7268_ == 0u);
                                        }
                                        let _e7272_ = phi_13748_;
                                        let _e7275_ = bitcast<u32>(_e7254_.z);
                                        let _e7276_ = (_e7275_ & 2139095040u);
                                        if (_e7276_ == 2139095040u) {
                                            phi_13764_ = true;
                                        } else {
                                            phi_13764_ = (_e7276_ == 0u);
                                        }
                                        let _e7280_ = phi_13764_;
                                        let _e7283_ = bitcast<u32>(_e7257_.w);
                                        let _e7284_ = (_e7283_ & 2139095040u);
                                        if (_e7284_ == 2139095040u) {
                                            phi_13780_ = true;
                                        } else {
                                            phi_13780_ = (_e7284_ == 0u);
                                        }
                                        let _e7288_ = phi_13780_;
                                        let _e12075 = subgroupAdd(bitcast<f32>(select(_e7259_, 0u, _e7264_)));
                                        let _e12079 = subgroupAdd(bitcast<f32>(select(_e7267_, 0u, _e7272_)));
                                        let _e12083 = subgroupAdd(bitcast<f32>(select(_e7275_, 0u, _e7280_)));
                                        let _e12087 = subgroupAdd(bitcast<f32>(select(_e7283_, 0u, _e7288_)));
                                        if _e7147_ {
                                            phi_13795_ = array<f32, 4>(_e12075, _e12079, _e12083, _e12087);
                                        } else {
                                            phi_13795_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                        }
                                        let _e7297_ = phi_13795_;
                                        if _e7152_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7110_] = _e7297_[0];
                                        if _e7156_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7155_] = _e7297_[1];
                                        if _e7160_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7159_] = _e7297_[2];
                                        if _e7164_ {
                                        } else {
                                            break;
                                        }
                                        scan_scratch[_e7163_] = _e7297_[3];
                                        workgroupBarrier();
                                        phi_13828_ = 128u;
                                        loop {
                                            let _e7303_ = phi_13828_;
                                            let _e7304_ = (_e7303_ > 0u);
                                            if _e7304_ {
                                                if (_e7110_ < _e7303_) {
                                                    let _e7306_ = (_e7110_ + _e7303_);
                                                    if (_e7306_ < 1024u) {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7309_ = scan_scratch[_e7306_];
                                                    if _e7152_ {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7310_ = scan_scratch[_e7110_];
                                                    scan_scratch[_e7110_] = (_e7310_ + _e7309_);
                                                    let _e7312_ = (256u + _e7306_);
                                                    if (_e7312_ < 1024u) {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7315_ = scan_scratch[_e7312_];
                                                    if _e7156_ {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7316_ = scan_scratch[_e7155_];
                                                    scan_scratch[_e7155_] = (_e7316_ + _e7315_);
                                                    let _e7318_ = (512u + _e7306_);
                                                    if (_e7318_ < 1024u) {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7321_ = scan_scratch[_e7318_];
                                                    if _e7160_ {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7322_ = scan_scratch[_e7159_];
                                                    scan_scratch[_e7159_] = (_e7322_ + _e7321_);
                                                    let _e7324_ = (768u + _e7306_);
                                                    if (_e7324_ < 1024u) {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7327_ = scan_scratch[_e7324_];
                                                    if _e7164_ {
                                                    } else {
                                                        phi_20038_ = true;
                                                        break;
                                                    }
                                                    let _e7328_ = scan_scratch[_e7163_];
                                                    scan_scratch[_e7163_] = (_e7328_ + _e7327_);
                                                }
                                                workgroupBarrier();
                                                phi_13829_ = (_e7303_ >> bitcast<u32>(1i));
                                            } else {
                                                phi_13829_ = u32();
                                            }
                                            let _e7333_ = phi_13829_;
                                            phi_13828_ = _e7333_;
                                            phi_20038_ = _e7200_;
                                            if !(_e7304_) {
                                                break;
                                            }
                                        }
                                        let _e7336_ = phi_20038_;
                                        if _e7336_ {
                                            break;
                                        }
                                        let _e7337_ = scan_scratch[0];
                                        let _e7338_ = bitcast<u32>(_e7337_);
                                        let _e7339_ = (_e7338_ & 2139095040u);
                                        if (_e7339_ == 2139095040u) {
                                            phi_13929_ = true;
                                        } else {
                                            phi_13929_ = (_e7339_ == 0u);
                                        }
                                        let _e7343_ = phi_13929_;
                                        let _e7346_ = scan_scratch[256];
                                        let _e7347_ = bitcast<u32>(_e7346_);
                                        let _e7348_ = (_e7347_ & 2139095040u);
                                        if (_e7348_ == 2139095040u) {
                                            phi_13947_ = true;
                                        } else {
                                            phi_13947_ = (_e7348_ == 0u);
                                        }
                                        let _e7352_ = phi_13947_;
                                        let _e7355_ = scan_scratch[512];
                                        let _e7356_ = bitcast<u32>(_e7355_);
                                        let _e7357_ = (_e7356_ & 2139095040u);
                                        if (_e7357_ == 2139095040u) {
                                            phi_13965_ = true;
                                        } else {
                                            phi_13965_ = (_e7357_ == 0u);
                                        }
                                        let _e7361_ = phi_13965_;
                                        let _e7364_ = scan_scratch[768];
                                        let _e7365_ = bitcast<u32>(_e7364_);
                                        let _e7366_ = (_e7365_ & 2139095040u);
                                        if (_e7366_ == 2139095040u) {
                                            phi_13983_ = true;
                                        } else {
                                            phi_13983_ = (_e7366_ == 0u);
                                        }
                                        let _e7370_ = phi_13983_;
                                        workgroupBarrier();
                                        if _e7241_ {
                                            let _e7374_ = (_e7246_ < _e104_);
                                            if _e7374_ {
                                                if _e7374_ {
                                                } else {
                                                    break;
                                                }
                                                param_grads.member[_e7246_] = vec4<f32>(bitcast<f32>(select(_e7338_, 0u, _e7343_)), bitcast<f32>(select(_e7347_, 0u, _e7352_)), bitcast<f32>(select(_e7356_, 0u, _e7361_)), bitcast<f32>(select(_e7365_, 0u, _e7370_)));
                                            }
                                        }
                                        if _e282_ {
                                            let _e7377_ = (_e7097_ + 2u);
                                            let _e7379_ = local_95_;
                                            let _e7382_ = local_96_;
                                            let _e7385_ = local_97_;
                                            let _e7388_ = local_98_;
                                            let _e7390_ = bitcast<u32>(_e7379_.x);
                                            let _e7391_ = (_e7390_ & 2139095040u);
                                            if (_e7391_ == 2139095040u) {
                                                phi_14023_ = true;
                                            } else {
                                                phi_14023_ = (_e7391_ == 0u);
                                            }
                                            let _e7395_ = phi_14023_;
                                            let _e7398_ = bitcast<u32>(_e7382_.y);
                                            let _e7399_ = (_e7398_ & 2139095040u);
                                            if (_e7399_ == 2139095040u) {
                                                phi_14039_ = true;
                                            } else {
                                                phi_14039_ = (_e7399_ == 0u);
                                            }
                                            let _e7403_ = phi_14039_;
                                            let _e7406_ = bitcast<u32>(_e7385_.z);
                                            let _e7407_ = (_e7406_ & 2139095040u);
                                            if (_e7407_ == 2139095040u) {
                                                phi_14055_ = true;
                                            } else {
                                                phi_14055_ = (_e7407_ == 0u);
                                            }
                                            let _e7411_ = phi_14055_;
                                            let _e7414_ = bitcast<u32>(_e7388_.w);
                                            let _e7415_ = (_e7414_ & 2139095040u);
                                            if (_e7415_ == 2139095040u) {
                                                phi_14071_ = true;
                                            } else {
                                                phi_14071_ = (_e7415_ == 0u);
                                            }
                                            let _e7419_ = phi_14071_;
                                            let _e12292 = subgroupAdd(bitcast<f32>(select(_e7390_, 0u, _e7395_)));
                                            let _e12296 = subgroupAdd(bitcast<f32>(select(_e7398_, 0u, _e7403_)));
                                            let _e12300 = subgroupAdd(bitcast<f32>(select(_e7406_, 0u, _e7411_)));
                                            let _e12304 = subgroupAdd(bitcast<f32>(select(_e7414_, 0u, _e7419_)));
                                            if _e7147_ {
                                                phi_14086_ = array<f32, 4>(_e12292, _e12296, _e12300, _e12304);
                                            } else {
                                                phi_14086_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7428_ = phi_14086_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e7428_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e7428_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e7428_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e7428_[3];
                                            workgroupBarrier();
                                            phi_14119_ = 128u;
                                            loop {
                                                let _e7434_ = phi_14119_;
                                                let _e7435_ = (_e7434_ > 0u);
                                                if _e7435_ {
                                                    if (_e7110_ < _e7434_) {
                                                        let _e7437_ = (_e7110_ + _e7434_);
                                                        if (_e7437_ < 1024u) {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7440_ = scan_scratch[_e7437_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7441_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7441_ + _e7440_);
                                                        let _e7443_ = (256u + _e7437_);
                                                        if (_e7443_ < 1024u) {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7446_ = scan_scratch[_e7443_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7447_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e7447_ + _e7446_);
                                                        let _e7449_ = (512u + _e7437_);
                                                        if (_e7449_ < 1024u) {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7452_ = scan_scratch[_e7449_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7453_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e7453_ + _e7452_);
                                                        let _e7455_ = (768u + _e7437_);
                                                        if (_e7455_ < 1024u) {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7458_ = scan_scratch[_e7455_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20061_ = true;
                                                            break;
                                                        }
                                                        let _e7459_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e7459_ + _e7458_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14120_ = (_e7434_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14120_ = u32();
                                                }
                                                let _e7464_ = phi_14120_;
                                                phi_14119_ = _e7464_;
                                                phi_20061_ = _e7336_;
                                                if !(_e7435_) {
                                                    break;
                                                }
                                            }
                                            let _e7467_ = phi_20061_;
                                            if _e7467_ {
                                                break;
                                            }
                                            let _e7468_ = scan_scratch[0];
                                            let _e7469_ = bitcast<u32>(_e7468_);
                                            let _e7470_ = (_e7469_ & 2139095040u);
                                            if (_e7470_ == 2139095040u) {
                                                phi_14220_ = true;
                                            } else {
                                                phi_14220_ = (_e7470_ == 0u);
                                            }
                                            let _e7474_ = phi_14220_;
                                            let _e7477_ = scan_scratch[256];
                                            let _e7478_ = bitcast<u32>(_e7477_);
                                            let _e7479_ = (_e7478_ & 2139095040u);
                                            if (_e7479_ == 2139095040u) {
                                                phi_14238_ = true;
                                            } else {
                                                phi_14238_ = (_e7479_ == 0u);
                                            }
                                            let _e7483_ = phi_14238_;
                                            let _e7486_ = scan_scratch[512];
                                            let _e7487_ = bitcast<u32>(_e7486_);
                                            let _e7488_ = (_e7487_ & 2139095040u);
                                            if (_e7488_ == 2139095040u) {
                                                phi_14256_ = true;
                                            } else {
                                                phi_14256_ = (_e7488_ == 0u);
                                            }
                                            let _e7492_ = phi_14256_;
                                            let _e7495_ = scan_scratch[768];
                                            let _e7496_ = bitcast<u32>(_e7495_);
                                            let _e7497_ = (_e7496_ & 2139095040u);
                                            if (_e7497_ == 2139095040u) {
                                                phi_14274_ = true;
                                            } else {
                                                phi_14274_ = (_e7497_ == 0u);
                                            }
                                            let _e7501_ = phi_14274_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e7505_ = (_e7377_ < _e104_);
                                                if _e7505_ {
                                                    if _e7505_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7377_] = vec4<f32>(bitcast<f32>(select(_e7469_, 0u, _e7474_)), bitcast<f32>(select(_e7478_, 0u, _e7483_)), bitcast<f32>(select(_e7487_, 0u, _e7492_)), bitcast<f32>(select(_e7496_, 0u, _e7501_)));
                                                }
                                            }
                                            let _e7508_ = (_e7097_ + 3u);
                                            let _e7510_ = local_99_;
                                            let _e7513_ = local_100_;
                                            let _e7516_ = local_101_;
                                            let _e7519_ = local_102_;
                                            let _e7521_ = bitcast<u32>(_e7510_.x);
                                            let _e7522_ = (_e7521_ & 2139095040u);
                                            if (_e7522_ == 2139095040u) {
                                                phi_14311_ = true;
                                            } else {
                                                phi_14311_ = (_e7522_ == 0u);
                                            }
                                            let _e7526_ = phi_14311_;
                                            let _e7529_ = bitcast<u32>(_e7513_.y);
                                            let _e7530_ = (_e7529_ & 2139095040u);
                                            if (_e7530_ == 2139095040u) {
                                                phi_14327_ = true;
                                            } else {
                                                phi_14327_ = (_e7530_ == 0u);
                                            }
                                            let _e7534_ = phi_14327_;
                                            let _e7537_ = bitcast<u32>(_e7516_.z);
                                            let _e7538_ = (_e7537_ & 2139095040u);
                                            if (_e7538_ == 2139095040u) {
                                                phi_14343_ = true;
                                            } else {
                                                phi_14343_ = (_e7538_ == 0u);
                                            }
                                            let _e7542_ = phi_14343_;
                                            let _e7545_ = bitcast<u32>(_e7519_.w);
                                            let _e7546_ = (_e7545_ & 2139095040u);
                                            if (_e7546_ == 2139095040u) {
                                                phi_14359_ = true;
                                            } else {
                                                phi_14359_ = (_e7546_ == 0u);
                                            }
                                            let _e7550_ = phi_14359_;
                                            let _e12509 = subgroupAdd(bitcast<f32>(select(_e7521_, 0u, _e7526_)));
                                            let _e12513 = subgroupAdd(bitcast<f32>(select(_e7529_, 0u, _e7534_)));
                                            let _e12517 = subgroupAdd(bitcast<f32>(select(_e7537_, 0u, _e7542_)));
                                            let _e12521 = subgroupAdd(bitcast<f32>(select(_e7545_, 0u, _e7550_)));
                                            if _e7147_ {
                                                phi_14374_ = array<f32, 4>(_e12509, _e12513, _e12517, _e12521);
                                            } else {
                                                phi_14374_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7559_ = phi_14374_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e7559_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e7559_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e7559_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e7559_[3];
                                            workgroupBarrier();
                                            phi_14407_ = 128u;
                                            loop {
                                                let _e7565_ = phi_14407_;
                                                let _e7566_ = (_e7565_ > 0u);
                                                if _e7566_ {
                                                    if (_e7110_ < _e7565_) {
                                                        let _e7568_ = (_e7110_ + _e7565_);
                                                        if (_e7568_ < 1024u) {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7571_ = scan_scratch[_e7568_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7572_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7572_ + _e7571_);
                                                        let _e7574_ = (256u + _e7568_);
                                                        if (_e7574_ < 1024u) {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7577_ = scan_scratch[_e7574_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7578_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e7578_ + _e7577_);
                                                        let _e7580_ = (512u + _e7568_);
                                                        if (_e7580_ < 1024u) {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7583_ = scan_scratch[_e7580_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7584_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e7584_ + _e7583_);
                                                        let _e7586_ = (768u + _e7568_);
                                                        if (_e7586_ < 1024u) {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7589_ = scan_scratch[_e7586_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20084_ = true;
                                                            break;
                                                        }
                                                        let _e7590_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e7590_ + _e7589_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14408_ = (_e7565_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14408_ = u32();
                                                }
                                                let _e7595_ = phi_14408_;
                                                phi_14407_ = _e7595_;
                                                phi_20084_ = _e7467_;
                                                if !(_e7566_) {
                                                    break;
                                                }
                                            }
                                            let _e7598_ = phi_20084_;
                                            if _e7598_ {
                                                break;
                                            }
                                            let _e7599_ = scan_scratch[0];
                                            let _e7600_ = bitcast<u32>(_e7599_);
                                            let _e7601_ = (_e7600_ & 2139095040u);
                                            if (_e7601_ == 2139095040u) {
                                                phi_14508_ = true;
                                            } else {
                                                phi_14508_ = (_e7601_ == 0u);
                                            }
                                            let _e7605_ = phi_14508_;
                                            let _e7608_ = scan_scratch[256];
                                            let _e7609_ = bitcast<u32>(_e7608_);
                                            let _e7610_ = (_e7609_ & 2139095040u);
                                            if (_e7610_ == 2139095040u) {
                                                phi_14526_ = true;
                                            } else {
                                                phi_14526_ = (_e7610_ == 0u);
                                            }
                                            let _e7614_ = phi_14526_;
                                            let _e7617_ = scan_scratch[512];
                                            let _e7618_ = bitcast<u32>(_e7617_);
                                            let _e7619_ = (_e7618_ & 2139095040u);
                                            if (_e7619_ == 2139095040u) {
                                                phi_14544_ = true;
                                            } else {
                                                phi_14544_ = (_e7619_ == 0u);
                                            }
                                            let _e7623_ = phi_14544_;
                                            let _e7626_ = scan_scratch[768];
                                            let _e7627_ = bitcast<u32>(_e7626_);
                                            let _e7628_ = (_e7627_ & 2139095040u);
                                            if (_e7628_ == 2139095040u) {
                                                phi_14562_ = true;
                                            } else {
                                                phi_14562_ = (_e7628_ == 0u);
                                            }
                                            let _e7632_ = phi_14562_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e7636_ = (_e7508_ < _e104_);
                                                if _e7636_ {
                                                    if _e7636_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7508_] = vec4<f32>(bitcast<f32>(select(_e7600_, 0u, _e7605_)), bitcast<f32>(select(_e7609_, 0u, _e7614_)), bitcast<f32>(select(_e7618_, 0u, _e7623_)), bitcast<f32>(select(_e7627_, 0u, _e7632_)));
                                                }
                                            }
                                            let _e7639_ = (_e7097_ + 4u);
                                            let _e7641_ = local_103_;
                                            let _e7644_ = local_104_;
                                            let _e7647_ = local_105_;
                                            let _e7650_ = local_106_;
                                            let _e7652_ = bitcast<u32>(_e7641_.x);
                                            let _e7653_ = (_e7652_ & 2139095040u);
                                            if (_e7653_ == 2139095040u) {
                                                phi_14599_ = true;
                                            } else {
                                                phi_14599_ = (_e7653_ == 0u);
                                            }
                                            let _e7657_ = phi_14599_;
                                            let _e7660_ = bitcast<u32>(_e7644_.y);
                                            let _e7661_ = (_e7660_ & 2139095040u);
                                            if (_e7661_ == 2139095040u) {
                                                phi_14615_ = true;
                                            } else {
                                                phi_14615_ = (_e7661_ == 0u);
                                            }
                                            let _e7665_ = phi_14615_;
                                            let _e7668_ = bitcast<u32>(_e7647_.z);
                                            let _e7669_ = (_e7668_ & 2139095040u);
                                            if (_e7669_ == 2139095040u) {
                                                phi_14631_ = true;
                                            } else {
                                                phi_14631_ = (_e7669_ == 0u);
                                            }
                                            let _e7673_ = phi_14631_;
                                            let _e7676_ = bitcast<u32>(_e7650_.w);
                                            let _e7677_ = (_e7676_ & 2139095040u);
                                            if (_e7677_ == 2139095040u) {
                                                phi_14647_ = true;
                                            } else {
                                                phi_14647_ = (_e7677_ == 0u);
                                            }
                                            let _e7681_ = phi_14647_;
                                            let _e12726 = subgroupAdd(bitcast<f32>(select(_e7652_, 0u, _e7657_)));
                                            let _e12730 = subgroupAdd(bitcast<f32>(select(_e7660_, 0u, _e7665_)));
                                            let _e12734 = subgroupAdd(bitcast<f32>(select(_e7668_, 0u, _e7673_)));
                                            let _e12738 = subgroupAdd(bitcast<f32>(select(_e7676_, 0u, _e7681_)));
                                            if _e7147_ {
                                                phi_14662_ = array<f32, 4>(_e12726, _e12730, _e12734, _e12738);
                                            } else {
                                                phi_14662_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7690_ = phi_14662_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e7690_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e7690_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e7690_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e7690_[3];
                                            workgroupBarrier();
                                            phi_14695_ = 128u;
                                            loop {
                                                let _e7696_ = phi_14695_;
                                                let _e7697_ = (_e7696_ > 0u);
                                                if _e7697_ {
                                                    if (_e7110_ < _e7696_) {
                                                        let _e7699_ = (_e7110_ + _e7696_);
                                                        if (_e7699_ < 1024u) {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7702_ = scan_scratch[_e7699_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7703_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7703_ + _e7702_);
                                                        let _e7705_ = (256u + _e7699_);
                                                        if (_e7705_ < 1024u) {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7708_ = scan_scratch[_e7705_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7709_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e7709_ + _e7708_);
                                                        let _e7711_ = (512u + _e7699_);
                                                        if (_e7711_ < 1024u) {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7714_ = scan_scratch[_e7711_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7715_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e7715_ + _e7714_);
                                                        let _e7717_ = (768u + _e7699_);
                                                        if (_e7717_ < 1024u) {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7720_ = scan_scratch[_e7717_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20107_ = true;
                                                            break;
                                                        }
                                                        let _e7721_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e7721_ + _e7720_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14696_ = (_e7696_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14696_ = u32();
                                                }
                                                let _e7726_ = phi_14696_;
                                                phi_14695_ = _e7726_;
                                                phi_20107_ = _e7598_;
                                                if !(_e7697_) {
                                                    break;
                                                }
                                            }
                                            let _e7729_ = phi_20107_;
                                            if _e7729_ {
                                                break;
                                            }
                                            let _e7730_ = scan_scratch[0];
                                            let _e7731_ = bitcast<u32>(_e7730_);
                                            let _e7732_ = (_e7731_ & 2139095040u);
                                            if (_e7732_ == 2139095040u) {
                                                phi_14796_ = true;
                                            } else {
                                                phi_14796_ = (_e7732_ == 0u);
                                            }
                                            let _e7736_ = phi_14796_;
                                            let _e7739_ = scan_scratch[256];
                                            let _e7740_ = bitcast<u32>(_e7739_);
                                            let _e7741_ = (_e7740_ & 2139095040u);
                                            if (_e7741_ == 2139095040u) {
                                                phi_14814_ = true;
                                            } else {
                                                phi_14814_ = (_e7741_ == 0u);
                                            }
                                            let _e7745_ = phi_14814_;
                                            let _e7748_ = scan_scratch[512];
                                            let _e7749_ = bitcast<u32>(_e7748_);
                                            let _e7750_ = (_e7749_ & 2139095040u);
                                            if (_e7750_ == 2139095040u) {
                                                phi_14832_ = true;
                                            } else {
                                                phi_14832_ = (_e7750_ == 0u);
                                            }
                                            let _e7754_ = phi_14832_;
                                            let _e7757_ = scan_scratch[768];
                                            let _e7758_ = bitcast<u32>(_e7757_);
                                            let _e7759_ = (_e7758_ & 2139095040u);
                                            if (_e7759_ == 2139095040u) {
                                                phi_14850_ = true;
                                            } else {
                                                phi_14850_ = (_e7759_ == 0u);
                                            }
                                            let _e7763_ = phi_14850_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e7767_ = (_e7639_ < _e104_);
                                                if _e7767_ {
                                                    if _e7767_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7639_] = vec4<f32>(bitcast<f32>(select(_e7731_, 0u, _e7736_)), bitcast<f32>(select(_e7740_, 0u, _e7745_)), bitcast<f32>(select(_e7749_, 0u, _e7754_)), bitcast<f32>(select(_e7758_, 0u, _e7763_)));
                                                }
                                            }
                                            phi_20143_ = _e7729_;
                                        } else {
                                            phi_20143_ = _e7336_;
                                        }
                                        let _e7771_ = phi_20143_;
                                        if (_e285_ != 2u) {
                                            let _e7773_ = (_e7097_ + 5u);
                                            let _e7778_ = bitcast<u32>(_e4146_.x);
                                            let _e7779_ = (_e7778_ & 2139095040u);
                                            if (_e7779_ == 2139095040u) {
                                                phi_14891_ = true;
                                            } else {
                                                phi_14891_ = (_e7779_ == 0u);
                                            }
                                            let _e7783_ = phi_14891_;
                                            let _e7786_ = bitcast<u32>(_e4146_.y);
                                            let _e7787_ = (_e7786_ & 2139095040u);
                                            if (_e7787_ == 2139095040u) {
                                                phi_14907_ = true;
                                            } else {
                                                phi_14907_ = (_e7787_ == 0u);
                                            }
                                            let _e7791_ = phi_14907_;
                                            let _e7794_ = bitcast<u32>(_e4146_.z);
                                            let _e7795_ = (_e7794_ & 2139095040u);
                                            if (_e7795_ == 2139095040u) {
                                                phi_14923_ = true;
                                            } else {
                                                phi_14923_ = (_e7795_ == 0u);
                                            }
                                            let _e7799_ = phi_14923_;
                                            let _e7802_ = bitcast<u32>(_e4146_.w);
                                            let _e7803_ = (_e7802_ & 2139095040u);
                                            if (_e7803_ == 2139095040u) {
                                                phi_14939_ = true;
                                            } else {
                                                phi_14939_ = (_e7803_ == 0u);
                                            }
                                            let _e7807_ = phi_14939_;
                                            let _e12942 = subgroupAdd(bitcast<f32>(select(_e7778_, 0u, _e7783_)));
                                            let _e12946 = subgroupAdd(bitcast<f32>(select(_e7786_, 0u, _e7791_)));
                                            let _e12950 = subgroupAdd(bitcast<f32>(select(_e7794_, 0u, _e7799_)));
                                            let _e12954 = subgroupAdd(bitcast<f32>(select(_e7802_, 0u, _e7807_)));
                                            if _e7147_ {
                                                phi_14954_ = array<f32, 4>(_e12942, _e12946, _e12950, _e12954);
                                            } else {
                                                phi_14954_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7816_ = phi_14954_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e7816_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e7816_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e7816_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e7816_[3];
                                            workgroupBarrier();
                                            phi_14987_ = 128u;
                                            loop {
                                                let _e7822_ = phi_14987_;
                                                let _e7823_ = (_e7822_ > 0u);
                                                if _e7823_ {
                                                    if (_e7110_ < _e7822_) {
                                                        let _e7825_ = (_e7110_ + _e7822_);
                                                        if (_e7825_ < 1024u) {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7828_ = scan_scratch[_e7825_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7829_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7829_ + _e7828_);
                                                        let _e7831_ = (256u + _e7825_);
                                                        if (_e7831_ < 1024u) {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7834_ = scan_scratch[_e7831_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7835_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e7835_ + _e7834_);
                                                        let _e7837_ = (512u + _e7825_);
                                                        if (_e7837_ < 1024u) {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7840_ = scan_scratch[_e7837_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7841_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e7841_ + _e7840_);
                                                        let _e7843_ = (768u + _e7825_);
                                                        if (_e7843_ < 1024u) {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7846_ = scan_scratch[_e7843_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20130_ = true;
                                                            break;
                                                        }
                                                        let _e7847_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e7847_ + _e7846_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_14988_ = (_e7822_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_14988_ = u32();
                                                }
                                                let _e7852_ = phi_14988_;
                                                phi_14987_ = _e7852_;
                                                phi_20130_ = _e7771_;
                                                if !(_e7823_) {
                                                    break;
                                                }
                                            }
                                            let _e7855_ = phi_20130_;
                                            if _e7855_ {
                                                break;
                                            }
                                            let _e7856_ = scan_scratch[0];
                                            let _e7857_ = bitcast<u32>(_e7856_);
                                            let _e7858_ = (_e7857_ & 2139095040u);
                                            if (_e7858_ == 2139095040u) {
                                                phi_15088_ = true;
                                            } else {
                                                phi_15088_ = (_e7858_ == 0u);
                                            }
                                            let _e7862_ = phi_15088_;
                                            let _e7865_ = scan_scratch[256];
                                            let _e7866_ = bitcast<u32>(_e7865_);
                                            let _e7867_ = (_e7866_ & 2139095040u);
                                            if (_e7867_ == 2139095040u) {
                                                phi_15106_ = true;
                                            } else {
                                                phi_15106_ = (_e7867_ == 0u);
                                            }
                                            let _e7871_ = phi_15106_;
                                            let _e7874_ = scan_scratch[512];
                                            let _e7875_ = bitcast<u32>(_e7874_);
                                            let _e7876_ = (_e7875_ & 2139095040u);
                                            if (_e7876_ == 2139095040u) {
                                                phi_15124_ = true;
                                            } else {
                                                phi_15124_ = (_e7876_ == 0u);
                                            }
                                            let _e7880_ = phi_15124_;
                                            let _e7883_ = scan_scratch[768];
                                            let _e7884_ = bitcast<u32>(_e7883_);
                                            let _e7885_ = (_e7884_ & 2139095040u);
                                            if (_e7885_ == 2139095040u) {
                                                phi_15142_ = true;
                                            } else {
                                                phi_15142_ = (_e7885_ == 0u);
                                            }
                                            let _e7889_ = phi_15142_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e7893_ = (_e7773_ < _e104_);
                                                if _e7893_ {
                                                    if _e7893_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7773_] = vec4<f32>(bitcast<f32>(select(_e7857_, 0u, _e7862_)), bitcast<f32>(select(_e7866_, 0u, _e7871_)), bitcast<f32>(select(_e7875_, 0u, _e7880_)), bitcast<f32>(select(_e7884_, 0u, _e7889_)));
                                                }
                                            }
                                            let _e7896_ = (_e7097_ + 6u);
                                            let _e7901_ = bitcast<u32>(_e4144_.x);
                                            let _e7902_ = (_e7901_ & 2139095040u);
                                            if (_e7902_ == 2139095040u) {
                                                phi_15179_ = true;
                                            } else {
                                                phi_15179_ = (_e7902_ == 0u);
                                            }
                                            let _e7906_ = phi_15179_;
                                            let _e7909_ = bitcast<u32>(_e4144_.y);
                                            let _e7910_ = (_e7909_ & 2139095040u);
                                            if (_e7910_ == 2139095040u) {
                                                phi_15195_ = true;
                                            } else {
                                                phi_15195_ = (_e7910_ == 0u);
                                            }
                                            let _e7914_ = phi_15195_;
                                            let _e7917_ = bitcast<u32>(_e4144_.z);
                                            let _e7918_ = (_e7917_ & 2139095040u);
                                            if (_e7918_ == 2139095040u) {
                                                phi_15211_ = true;
                                            } else {
                                                phi_15211_ = (_e7918_ == 0u);
                                            }
                                            let _e7922_ = phi_15211_;
                                            let _e7925_ = bitcast<u32>(_e4144_.w);
                                            let _e7926_ = (_e7925_ & 2139095040u);
                                            if (_e7926_ == 2139095040u) {
                                                phi_15227_ = true;
                                            } else {
                                                phi_15227_ = (_e7926_ == 0u);
                                            }
                                            let _e7930_ = phi_15227_;
                                            let _e13155 = subgroupAdd(bitcast<f32>(select(_e7901_, 0u, _e7906_)));
                                            let _e13159 = subgroupAdd(bitcast<f32>(select(_e7909_, 0u, _e7914_)));
                                            let _e13163 = subgroupAdd(bitcast<f32>(select(_e7917_, 0u, _e7922_)));
                                            let _e13167 = subgroupAdd(bitcast<f32>(select(_e7925_, 0u, _e7930_)));
                                            if _e7147_ {
                                                phi_15242_ = array<f32, 4>(_e13155, _e13159, _e13163, _e13167);
                                            } else {
                                                phi_15242_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e7939_ = phi_15242_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e7939_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e7939_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e7939_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e7939_[3];
                                            workgroupBarrier();
                                            phi_15275_ = 128u;
                                            loop {
                                                let _e7945_ = phi_15275_;
                                                let _e7946_ = (_e7945_ > 0u);
                                                if _e7946_ {
                                                    if (_e7110_ < _e7945_) {
                                                        let _e7948_ = (_e7110_ + _e7945_);
                                                        if (_e7948_ < 1024u) {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7951_ = scan_scratch[_e7948_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7952_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e7952_ + _e7951_);
                                                        let _e7954_ = (256u + _e7948_);
                                                        if (_e7954_ < 1024u) {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7957_ = scan_scratch[_e7954_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7958_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e7958_ + _e7957_);
                                                        let _e7960_ = (512u + _e7948_);
                                                        if (_e7960_ < 1024u) {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7963_ = scan_scratch[_e7960_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7964_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e7964_ + _e7963_);
                                                        let _e7966_ = (768u + _e7948_);
                                                        if (_e7966_ < 1024u) {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7969_ = scan_scratch[_e7966_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20154_ = true;
                                                            break;
                                                        }
                                                        let _e7970_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e7970_ + _e7969_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15276_ = (_e7945_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15276_ = u32();
                                                }
                                                let _e7975_ = phi_15276_;
                                                phi_15275_ = _e7975_;
                                                phi_20154_ = _e7855_;
                                                if !(_e7946_) {
                                                    break;
                                                }
                                            }
                                            let _e7978_ = phi_20154_;
                                            if _e7978_ {
                                                break;
                                            }
                                            let _e7979_ = scan_scratch[0];
                                            let _e7980_ = bitcast<u32>(_e7979_);
                                            let _e7981_ = (_e7980_ & 2139095040u);
                                            if (_e7981_ == 2139095040u) {
                                                phi_15376_ = true;
                                            } else {
                                                phi_15376_ = (_e7981_ == 0u);
                                            }
                                            let _e7985_ = phi_15376_;
                                            let _e7988_ = scan_scratch[256];
                                            let _e7989_ = bitcast<u32>(_e7988_);
                                            let _e7990_ = (_e7989_ & 2139095040u);
                                            if (_e7990_ == 2139095040u) {
                                                phi_15394_ = true;
                                            } else {
                                                phi_15394_ = (_e7990_ == 0u);
                                            }
                                            let _e7994_ = phi_15394_;
                                            let _e7997_ = scan_scratch[512];
                                            let _e7998_ = bitcast<u32>(_e7997_);
                                            let _e7999_ = (_e7998_ & 2139095040u);
                                            if (_e7999_ == 2139095040u) {
                                                phi_15412_ = true;
                                            } else {
                                                phi_15412_ = (_e7999_ == 0u);
                                            }
                                            let _e8003_ = phi_15412_;
                                            let _e8006_ = scan_scratch[768];
                                            let _e8007_ = bitcast<u32>(_e8006_);
                                            let _e8008_ = (_e8007_ & 2139095040u);
                                            if (_e8008_ == 2139095040u) {
                                                phi_15430_ = true;
                                            } else {
                                                phi_15430_ = (_e8008_ == 0u);
                                            }
                                            let _e8012_ = phi_15430_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8016_ = (_e7896_ < _e104_);
                                                if _e8016_ {
                                                    if _e8016_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e7896_] = vec4<f32>(bitcast<f32>(select(_e7980_, 0u, _e7985_)), bitcast<f32>(select(_e7989_, 0u, _e7994_)), bitcast<f32>(select(_e7998_, 0u, _e8003_)), bitcast<f32>(select(_e8007_, 0u, _e8012_)));
                                                }
                                            }
                                            let _e8019_ = (_e7097_ + 7u);
                                            let _e8024_ = bitcast<u32>(_e4142_.x);
                                            let _e8025_ = (_e8024_ & 2139095040u);
                                            if (_e8025_ == 2139095040u) {
                                                phi_15467_ = true;
                                            } else {
                                                phi_15467_ = (_e8025_ == 0u);
                                            }
                                            let _e8029_ = phi_15467_;
                                            let _e8032_ = bitcast<u32>(_e4142_.y);
                                            let _e8033_ = (_e8032_ & 2139095040u);
                                            if (_e8033_ == 2139095040u) {
                                                phi_15483_ = true;
                                            } else {
                                                phi_15483_ = (_e8033_ == 0u);
                                            }
                                            let _e8037_ = phi_15483_;
                                            let _e8040_ = bitcast<u32>(_e4142_.z);
                                            let _e8041_ = (_e8040_ & 2139095040u);
                                            if (_e8041_ == 2139095040u) {
                                                phi_15499_ = true;
                                            } else {
                                                phi_15499_ = (_e8041_ == 0u);
                                            }
                                            let _e8045_ = phi_15499_;
                                            let _e8048_ = bitcast<u32>(_e4142_.w);
                                            let _e8049_ = (_e8048_ & 2139095040u);
                                            if (_e8049_ == 2139095040u) {
                                                phi_15515_ = true;
                                            } else {
                                                phi_15515_ = (_e8049_ == 0u);
                                            }
                                            let _e8053_ = phi_15515_;
                                            let _e13368 = subgroupAdd(bitcast<f32>(select(_e8024_, 0u, _e8029_)));
                                            let _e13372 = subgroupAdd(bitcast<f32>(select(_e8032_, 0u, _e8037_)));
                                            let _e13376 = subgroupAdd(bitcast<f32>(select(_e8040_, 0u, _e8045_)));
                                            let _e13380 = subgroupAdd(bitcast<f32>(select(_e8048_, 0u, _e8053_)));
                                            if _e7147_ {
                                                phi_15530_ = array<f32, 4>(_e13368, _e13372, _e13376, _e13380);
                                            } else {
                                                phi_15530_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8062_ = phi_15530_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8062_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8062_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8062_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8062_[3];
                                            workgroupBarrier();
                                            phi_15563_ = 128u;
                                            loop {
                                                let _e8068_ = phi_15563_;
                                                let _e8069_ = (_e8068_ > 0u);
                                                if _e8069_ {
                                                    if (_e7110_ < _e8068_) {
                                                        let _e8071_ = (_e7110_ + _e8068_);
                                                        if (_e8071_ < 1024u) {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8074_ = scan_scratch[_e8071_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8075_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8075_ + _e8074_);
                                                        let _e8077_ = (256u + _e8071_);
                                                        if (_e8077_ < 1024u) {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8080_ = scan_scratch[_e8077_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8081_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8081_ + _e8080_);
                                                        let _e8083_ = (512u + _e8071_);
                                                        if (_e8083_ < 1024u) {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8086_ = scan_scratch[_e8083_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8087_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8087_ + _e8086_);
                                                        let _e8089_ = (768u + _e8071_);
                                                        if (_e8089_ < 1024u) {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8092_ = scan_scratch[_e8089_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20177_ = true;
                                                            break;
                                                        }
                                                        let _e8093_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8093_ + _e8092_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15564_ = (_e8068_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15564_ = u32();
                                                }
                                                let _e8098_ = phi_15564_;
                                                phi_15563_ = _e8098_;
                                                phi_20177_ = _e7978_;
                                                if !(_e8069_) {
                                                    break;
                                                }
                                            }
                                            let _e8101_ = phi_20177_;
                                            if _e8101_ {
                                                break;
                                            }
                                            let _e8102_ = scan_scratch[0];
                                            let _e8103_ = bitcast<u32>(_e8102_);
                                            let _e8104_ = (_e8103_ & 2139095040u);
                                            if (_e8104_ == 2139095040u) {
                                                phi_15664_ = true;
                                            } else {
                                                phi_15664_ = (_e8104_ == 0u);
                                            }
                                            let _e8108_ = phi_15664_;
                                            let _e8111_ = scan_scratch[256];
                                            let _e8112_ = bitcast<u32>(_e8111_);
                                            let _e8113_ = (_e8112_ & 2139095040u);
                                            if (_e8113_ == 2139095040u) {
                                                phi_15682_ = true;
                                            } else {
                                                phi_15682_ = (_e8113_ == 0u);
                                            }
                                            let _e8117_ = phi_15682_;
                                            let _e8120_ = scan_scratch[512];
                                            let _e8121_ = bitcast<u32>(_e8120_);
                                            let _e8122_ = (_e8121_ & 2139095040u);
                                            if (_e8122_ == 2139095040u) {
                                                phi_15700_ = true;
                                            } else {
                                                phi_15700_ = (_e8122_ == 0u);
                                            }
                                            let _e8126_ = phi_15700_;
                                            let _e8129_ = scan_scratch[768];
                                            let _e8130_ = bitcast<u32>(_e8129_);
                                            let _e8131_ = (_e8130_ & 2139095040u);
                                            if (_e8131_ == 2139095040u) {
                                                phi_15718_ = true;
                                            } else {
                                                phi_15718_ = (_e8131_ == 0u);
                                            }
                                            let _e8135_ = phi_15718_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8139_ = (_e8019_ < _e104_);
                                                if _e8139_ {
                                                    if _e8139_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8019_] = vec4<f32>(bitcast<f32>(select(_e8103_, 0u, _e8108_)), bitcast<f32>(select(_e8112_, 0u, _e8117_)), bitcast<f32>(select(_e8121_, 0u, _e8126_)), bitcast<f32>(select(_e8130_, 0u, _e8135_)));
                                                }
                                            }
                                            let _e8143_ = (_e7097_ + 8u);
                                            let _e8148_ = bitcast<u32>(_e4150_[0].x);
                                            let _e8149_ = (_e8148_ & 2139095040u);
                                            if (_e8149_ == 2139095040u) {
                                                phi_15756_ = true;
                                            } else {
                                                phi_15756_ = (_e8149_ == 0u);
                                            }
                                            let _e8153_ = phi_15756_;
                                            let _e8156_ = bitcast<u32>(_e4150_[0].y);
                                            let _e8157_ = (_e8156_ & 2139095040u);
                                            if (_e8157_ == 2139095040u) {
                                                phi_15772_ = true;
                                            } else {
                                                phi_15772_ = (_e8157_ == 0u);
                                            }
                                            let _e8161_ = phi_15772_;
                                            let _e8164_ = bitcast<u32>(_e4150_[0].z);
                                            let _e8165_ = (_e8164_ & 2139095040u);
                                            if (_e8165_ == 2139095040u) {
                                                phi_15788_ = true;
                                            } else {
                                                phi_15788_ = (_e8165_ == 0u);
                                            }
                                            let _e8169_ = phi_15788_;
                                            let _e8172_ = bitcast<u32>(_e4150_[0].w);
                                            let _e8173_ = (_e8172_ & 2139095040u);
                                            if (_e8173_ == 2139095040u) {
                                                phi_15804_ = true;
                                            } else {
                                                phi_15804_ = (_e8173_ == 0u);
                                            }
                                            let _e8177_ = phi_15804_;
                                            let _e13585 = subgroupAdd(bitcast<f32>(select(_e8148_, 0u, _e8153_)));
                                            let _e13589 = subgroupAdd(bitcast<f32>(select(_e8156_, 0u, _e8161_)));
                                            let _e13593 = subgroupAdd(bitcast<f32>(select(_e8164_, 0u, _e8169_)));
                                            let _e13597 = subgroupAdd(bitcast<f32>(select(_e8172_, 0u, _e8177_)));
                                            if _e7147_ {
                                                phi_15819_ = array<f32, 4>(_e13585, _e13589, _e13593, _e13597);
                                            } else {
                                                phi_15819_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8186_ = phi_15819_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8186_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8186_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8186_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8186_[3];
                                            workgroupBarrier();
                                            phi_15852_ = 128u;
                                            loop {
                                                let _e8192_ = phi_15852_;
                                                let _e8193_ = (_e8192_ > 0u);
                                                if _e8193_ {
                                                    if (_e7110_ < _e8192_) {
                                                        let _e8195_ = (_e7110_ + _e8192_);
                                                        if (_e8195_ < 1024u) {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8198_ = scan_scratch[_e8195_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8199_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8199_ + _e8198_);
                                                        let _e8201_ = (256u + _e8195_);
                                                        if (_e8201_ < 1024u) {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8204_ = scan_scratch[_e8201_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8205_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8205_ + _e8204_);
                                                        let _e8207_ = (512u + _e8195_);
                                                        if (_e8207_ < 1024u) {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8210_ = scan_scratch[_e8207_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8211_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8211_ + _e8210_);
                                                        let _e8213_ = (768u + _e8195_);
                                                        if (_e8213_ < 1024u) {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8216_ = scan_scratch[_e8213_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20200_ = true;
                                                            break;
                                                        }
                                                        let _e8217_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8217_ + _e8216_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_15853_ = (_e8192_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_15853_ = u32();
                                                }
                                                let _e8222_ = phi_15853_;
                                                phi_15852_ = _e8222_;
                                                phi_20200_ = _e8101_;
                                                if !(_e8193_) {
                                                    break;
                                                }
                                            }
                                            let _e8225_ = phi_20200_;
                                            if _e8225_ {
                                                break;
                                            }
                                            let _e8226_ = scan_scratch[0];
                                            let _e8227_ = bitcast<u32>(_e8226_);
                                            let _e8228_ = (_e8227_ & 2139095040u);
                                            if (_e8228_ == 2139095040u) {
                                                phi_15953_ = true;
                                            } else {
                                                phi_15953_ = (_e8228_ == 0u);
                                            }
                                            let _e8232_ = phi_15953_;
                                            let _e8235_ = scan_scratch[256];
                                            let _e8236_ = bitcast<u32>(_e8235_);
                                            let _e8237_ = (_e8236_ & 2139095040u);
                                            if (_e8237_ == 2139095040u) {
                                                phi_15971_ = true;
                                            } else {
                                                phi_15971_ = (_e8237_ == 0u);
                                            }
                                            let _e8241_ = phi_15971_;
                                            let _e8244_ = scan_scratch[512];
                                            let _e8245_ = bitcast<u32>(_e8244_);
                                            let _e8246_ = (_e8245_ & 2139095040u);
                                            if (_e8246_ == 2139095040u) {
                                                phi_15989_ = true;
                                            } else {
                                                phi_15989_ = (_e8246_ == 0u);
                                            }
                                            let _e8250_ = phi_15989_;
                                            let _e8253_ = scan_scratch[768];
                                            let _e8254_ = bitcast<u32>(_e8253_);
                                            let _e8255_ = (_e8254_ & 2139095040u);
                                            if (_e8255_ == 2139095040u) {
                                                phi_16007_ = true;
                                            } else {
                                                phi_16007_ = (_e8255_ == 0u);
                                            }
                                            let _e8259_ = phi_16007_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8263_ = (_e8143_ < _e104_);
                                                if _e8263_ {
                                                    if _e8263_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8143_] = vec4<f32>(bitcast<f32>(select(_e8227_, 0u, _e8232_)), bitcast<f32>(select(_e8236_, 0u, _e8241_)), bitcast<f32>(select(_e8245_, 0u, _e8250_)), bitcast<f32>(select(_e8254_, 0u, _e8259_)));
                                                }
                                            }
                                            let _e8267_ = (_e7097_ + 9u);
                                            let _e8272_ = bitcast<u32>(_e4150_[1].x);
                                            let _e8273_ = (_e8272_ & 2139095040u);
                                            if (_e8273_ == 2139095040u) {
                                                phi_16045_ = true;
                                            } else {
                                                phi_16045_ = (_e8273_ == 0u);
                                            }
                                            let _e8277_ = phi_16045_;
                                            let _e8280_ = bitcast<u32>(_e4150_[1].y);
                                            let _e8281_ = (_e8280_ & 2139095040u);
                                            if (_e8281_ == 2139095040u) {
                                                phi_16061_ = true;
                                            } else {
                                                phi_16061_ = (_e8281_ == 0u);
                                            }
                                            let _e8285_ = phi_16061_;
                                            let _e8288_ = bitcast<u32>(_e4150_[1].z);
                                            let _e8289_ = (_e8288_ & 2139095040u);
                                            if (_e8289_ == 2139095040u) {
                                                phi_16077_ = true;
                                            } else {
                                                phi_16077_ = (_e8289_ == 0u);
                                            }
                                            let _e8293_ = phi_16077_;
                                            let _e8296_ = bitcast<u32>(_e4150_[1].w);
                                            let _e8297_ = (_e8296_ & 2139095040u);
                                            if (_e8297_ == 2139095040u) {
                                                phi_16093_ = true;
                                            } else {
                                                phi_16093_ = (_e8297_ == 0u);
                                            }
                                            let _e8301_ = phi_16093_;
                                            let _e13802 = subgroupAdd(bitcast<f32>(select(_e8272_, 0u, _e8277_)));
                                            let _e13806 = subgroupAdd(bitcast<f32>(select(_e8280_, 0u, _e8285_)));
                                            let _e13810 = subgroupAdd(bitcast<f32>(select(_e8288_, 0u, _e8293_)));
                                            let _e13814 = subgroupAdd(bitcast<f32>(select(_e8296_, 0u, _e8301_)));
                                            if _e7147_ {
                                                phi_16108_ = array<f32, 4>(_e13802, _e13806, _e13810, _e13814);
                                            } else {
                                                phi_16108_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8310_ = phi_16108_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8310_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8310_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8310_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8310_[3];
                                            workgroupBarrier();
                                            phi_16141_ = 128u;
                                            loop {
                                                let _e8316_ = phi_16141_;
                                                let _e8317_ = (_e8316_ > 0u);
                                                if _e8317_ {
                                                    if (_e7110_ < _e8316_) {
                                                        let _e8319_ = (_e7110_ + _e8316_);
                                                        if (_e8319_ < 1024u) {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8322_ = scan_scratch[_e8319_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8323_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8323_ + _e8322_);
                                                        let _e8325_ = (256u + _e8319_);
                                                        if (_e8325_ < 1024u) {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8328_ = scan_scratch[_e8325_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8329_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8329_ + _e8328_);
                                                        let _e8331_ = (512u + _e8319_);
                                                        if (_e8331_ < 1024u) {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8334_ = scan_scratch[_e8331_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8335_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8335_ + _e8334_);
                                                        let _e8337_ = (768u + _e8319_);
                                                        if (_e8337_ < 1024u) {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8340_ = scan_scratch[_e8337_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20223_ = true;
                                                            break;
                                                        }
                                                        let _e8341_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8341_ + _e8340_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16142_ = (_e8316_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16142_ = u32();
                                                }
                                                let _e8346_ = phi_16142_;
                                                phi_16141_ = _e8346_;
                                                phi_20223_ = _e8225_;
                                                if !(_e8317_) {
                                                    break;
                                                }
                                            }
                                            let _e8349_ = phi_20223_;
                                            if _e8349_ {
                                                break;
                                            }
                                            let _e8350_ = scan_scratch[0];
                                            let _e8351_ = bitcast<u32>(_e8350_);
                                            let _e8352_ = (_e8351_ & 2139095040u);
                                            if (_e8352_ == 2139095040u) {
                                                phi_16242_ = true;
                                            } else {
                                                phi_16242_ = (_e8352_ == 0u);
                                            }
                                            let _e8356_ = phi_16242_;
                                            let _e8359_ = scan_scratch[256];
                                            let _e8360_ = bitcast<u32>(_e8359_);
                                            let _e8361_ = (_e8360_ & 2139095040u);
                                            if (_e8361_ == 2139095040u) {
                                                phi_16260_ = true;
                                            } else {
                                                phi_16260_ = (_e8361_ == 0u);
                                            }
                                            let _e8365_ = phi_16260_;
                                            let _e8368_ = scan_scratch[512];
                                            let _e8369_ = bitcast<u32>(_e8368_);
                                            let _e8370_ = (_e8369_ & 2139095040u);
                                            if (_e8370_ == 2139095040u) {
                                                phi_16278_ = true;
                                            } else {
                                                phi_16278_ = (_e8370_ == 0u);
                                            }
                                            let _e8374_ = phi_16278_;
                                            let _e8377_ = scan_scratch[768];
                                            let _e8378_ = bitcast<u32>(_e8377_);
                                            let _e8379_ = (_e8378_ & 2139095040u);
                                            if (_e8379_ == 2139095040u) {
                                                phi_16296_ = true;
                                            } else {
                                                phi_16296_ = (_e8379_ == 0u);
                                            }
                                            let _e8383_ = phi_16296_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8387_ = (_e8267_ < _e104_);
                                                if _e8387_ {
                                                    if _e8387_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8267_] = vec4<f32>(bitcast<f32>(select(_e8351_, 0u, _e8356_)), bitcast<f32>(select(_e8360_, 0u, _e8365_)), bitcast<f32>(select(_e8369_, 0u, _e8374_)), bitcast<f32>(select(_e8378_, 0u, _e8383_)));
                                                }
                                            }
                                            let _e8391_ = (_e7097_ + 10u);
                                            let _e8396_ = bitcast<u32>(_e4150_[2].x);
                                            let _e8397_ = (_e8396_ & 2139095040u);
                                            if (_e8397_ == 2139095040u) {
                                                phi_16334_ = true;
                                            } else {
                                                phi_16334_ = (_e8397_ == 0u);
                                            }
                                            let _e8401_ = phi_16334_;
                                            let _e8404_ = bitcast<u32>(_e4150_[2].y);
                                            let _e8405_ = (_e8404_ & 2139095040u);
                                            if (_e8405_ == 2139095040u) {
                                                phi_16350_ = true;
                                            } else {
                                                phi_16350_ = (_e8405_ == 0u);
                                            }
                                            let _e8409_ = phi_16350_;
                                            let _e8412_ = bitcast<u32>(_e4150_[2].z);
                                            let _e8413_ = (_e8412_ & 2139095040u);
                                            if (_e8413_ == 2139095040u) {
                                                phi_16366_ = true;
                                            } else {
                                                phi_16366_ = (_e8413_ == 0u);
                                            }
                                            let _e8417_ = phi_16366_;
                                            let _e8420_ = bitcast<u32>(_e4150_[2].w);
                                            let _e8421_ = (_e8420_ & 2139095040u);
                                            if (_e8421_ == 2139095040u) {
                                                phi_16382_ = true;
                                            } else {
                                                phi_16382_ = (_e8421_ == 0u);
                                            }
                                            let _e8425_ = phi_16382_;
                                            let _e14019 = subgroupAdd(bitcast<f32>(select(_e8396_, 0u, _e8401_)));
                                            let _e14023 = subgroupAdd(bitcast<f32>(select(_e8404_, 0u, _e8409_)));
                                            let _e14027 = subgroupAdd(bitcast<f32>(select(_e8412_, 0u, _e8417_)));
                                            let _e14031 = subgroupAdd(bitcast<f32>(select(_e8420_, 0u, _e8425_)));
                                            if _e7147_ {
                                                phi_16397_ = array<f32, 4>(_e14019, _e14023, _e14027, _e14031);
                                            } else {
                                                phi_16397_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8434_ = phi_16397_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8434_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8434_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8434_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8434_[3];
                                            workgroupBarrier();
                                            phi_16430_ = 128u;
                                            loop {
                                                let _e8440_ = phi_16430_;
                                                let _e8441_ = (_e8440_ > 0u);
                                                if _e8441_ {
                                                    if (_e7110_ < _e8440_) {
                                                        let _e8443_ = (_e7110_ + _e8440_);
                                                        if (_e8443_ < 1024u) {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8446_ = scan_scratch[_e8443_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8447_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8447_ + _e8446_);
                                                        let _e8449_ = (256u + _e8443_);
                                                        if (_e8449_ < 1024u) {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8452_ = scan_scratch[_e8449_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8453_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8453_ + _e8452_);
                                                        let _e8455_ = (512u + _e8443_);
                                                        if (_e8455_ < 1024u) {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8458_ = scan_scratch[_e8455_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8459_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8459_ + _e8458_);
                                                        let _e8461_ = (768u + _e8443_);
                                                        if (_e8461_ < 1024u) {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8464_ = scan_scratch[_e8461_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20246_ = true;
                                                            break;
                                                        }
                                                        let _e8465_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8465_ + _e8464_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16431_ = (_e8440_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16431_ = u32();
                                                }
                                                let _e8470_ = phi_16431_;
                                                phi_16430_ = _e8470_;
                                                phi_20246_ = _e8349_;
                                                if !(_e8441_) {
                                                    break;
                                                }
                                            }
                                            let _e8473_ = phi_20246_;
                                            if _e8473_ {
                                                break;
                                            }
                                            let _e8474_ = scan_scratch[0];
                                            let _e8475_ = bitcast<u32>(_e8474_);
                                            let _e8476_ = (_e8475_ & 2139095040u);
                                            if (_e8476_ == 2139095040u) {
                                                phi_16531_ = true;
                                            } else {
                                                phi_16531_ = (_e8476_ == 0u);
                                            }
                                            let _e8480_ = phi_16531_;
                                            let _e8483_ = scan_scratch[256];
                                            let _e8484_ = bitcast<u32>(_e8483_);
                                            let _e8485_ = (_e8484_ & 2139095040u);
                                            if (_e8485_ == 2139095040u) {
                                                phi_16549_ = true;
                                            } else {
                                                phi_16549_ = (_e8485_ == 0u);
                                            }
                                            let _e8489_ = phi_16549_;
                                            let _e8492_ = scan_scratch[512];
                                            let _e8493_ = bitcast<u32>(_e8492_);
                                            let _e8494_ = (_e8493_ & 2139095040u);
                                            if (_e8494_ == 2139095040u) {
                                                phi_16567_ = true;
                                            } else {
                                                phi_16567_ = (_e8494_ == 0u);
                                            }
                                            let _e8498_ = phi_16567_;
                                            let _e8501_ = scan_scratch[768];
                                            let _e8502_ = bitcast<u32>(_e8501_);
                                            let _e8503_ = (_e8502_ & 2139095040u);
                                            if (_e8503_ == 2139095040u) {
                                                phi_16585_ = true;
                                            } else {
                                                phi_16585_ = (_e8503_ == 0u);
                                            }
                                            let _e8507_ = phi_16585_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8511_ = (_e8391_ < _e104_);
                                                if _e8511_ {
                                                    if _e8511_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8391_] = vec4<f32>(bitcast<f32>(select(_e8475_, 0u, _e8480_)), bitcast<f32>(select(_e8484_, 0u, _e8489_)), bitcast<f32>(select(_e8493_, 0u, _e8498_)), bitcast<f32>(select(_e8502_, 0u, _e8507_)));
                                                }
                                            }
                                            let _e8515_ = (_e7097_ + 11u);
                                            let _e8520_ = bitcast<u32>(_e4150_[3].x);
                                            let _e8521_ = (_e8520_ & 2139095040u);
                                            if (_e8521_ == 2139095040u) {
                                                phi_16623_ = true;
                                            } else {
                                                phi_16623_ = (_e8521_ == 0u);
                                            }
                                            let _e8525_ = phi_16623_;
                                            let _e8528_ = bitcast<u32>(_e4150_[3].y);
                                            let _e8529_ = (_e8528_ & 2139095040u);
                                            if (_e8529_ == 2139095040u) {
                                                phi_16639_ = true;
                                            } else {
                                                phi_16639_ = (_e8529_ == 0u);
                                            }
                                            let _e8533_ = phi_16639_;
                                            let _e8536_ = bitcast<u32>(_e4150_[3].z);
                                            let _e8537_ = (_e8536_ & 2139095040u);
                                            if (_e8537_ == 2139095040u) {
                                                phi_16655_ = true;
                                            } else {
                                                phi_16655_ = (_e8537_ == 0u);
                                            }
                                            let _e8541_ = phi_16655_;
                                            let _e8544_ = bitcast<u32>(_e4150_[3].w);
                                            let _e8545_ = (_e8544_ & 2139095040u);
                                            if (_e8545_ == 2139095040u) {
                                                phi_16671_ = true;
                                            } else {
                                                phi_16671_ = (_e8545_ == 0u);
                                            }
                                            let _e8549_ = phi_16671_;
                                            let _e14236 = subgroupAdd(bitcast<f32>(select(_e8520_, 0u, _e8525_)));
                                            let _e14240 = subgroupAdd(bitcast<f32>(select(_e8528_, 0u, _e8533_)));
                                            let _e14244 = subgroupAdd(bitcast<f32>(select(_e8536_, 0u, _e8541_)));
                                            let _e14248 = subgroupAdd(bitcast<f32>(select(_e8544_, 0u, _e8549_)));
                                            if _e7147_ {
                                                phi_16686_ = array<f32, 4>(_e14236, _e14240, _e14244, _e14248);
                                            } else {
                                                phi_16686_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8558_ = phi_16686_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8558_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8558_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8558_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8558_[3];
                                            workgroupBarrier();
                                            phi_16719_ = 128u;
                                            loop {
                                                let _e8564_ = phi_16719_;
                                                let _e8565_ = (_e8564_ > 0u);
                                                if _e8565_ {
                                                    if (_e7110_ < _e8564_) {
                                                        let _e8567_ = (_e7110_ + _e8564_);
                                                        if (_e8567_ < 1024u) {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8570_ = scan_scratch[_e8567_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8571_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8571_ + _e8570_);
                                                        let _e8573_ = (256u + _e8567_);
                                                        if (_e8573_ < 1024u) {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8576_ = scan_scratch[_e8573_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8577_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8577_ + _e8576_);
                                                        let _e8579_ = (512u + _e8567_);
                                                        if (_e8579_ < 1024u) {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8582_ = scan_scratch[_e8579_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8583_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8583_ + _e8582_);
                                                        let _e8585_ = (768u + _e8567_);
                                                        if (_e8585_ < 1024u) {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8588_ = scan_scratch[_e8585_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20269_ = true;
                                                            break;
                                                        }
                                                        let _e8589_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8589_ + _e8588_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_16720_ = (_e8564_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_16720_ = u32();
                                                }
                                                let _e8594_ = phi_16720_;
                                                phi_16719_ = _e8594_;
                                                phi_20269_ = _e8473_;
                                                if !(_e8565_) {
                                                    break;
                                                }
                                            }
                                            let _e8597_ = phi_20269_;
                                            if _e8597_ {
                                                break;
                                            }
                                            let _e8598_ = scan_scratch[0];
                                            let _e8599_ = bitcast<u32>(_e8598_);
                                            let _e8600_ = (_e8599_ & 2139095040u);
                                            if (_e8600_ == 2139095040u) {
                                                phi_16820_ = true;
                                            } else {
                                                phi_16820_ = (_e8600_ == 0u);
                                            }
                                            let _e8604_ = phi_16820_;
                                            let _e8607_ = scan_scratch[256];
                                            let _e8608_ = bitcast<u32>(_e8607_);
                                            let _e8609_ = (_e8608_ & 2139095040u);
                                            if (_e8609_ == 2139095040u) {
                                                phi_16838_ = true;
                                            } else {
                                                phi_16838_ = (_e8609_ == 0u);
                                            }
                                            let _e8613_ = phi_16838_;
                                            let _e8616_ = scan_scratch[512];
                                            let _e8617_ = bitcast<u32>(_e8616_);
                                            let _e8618_ = (_e8617_ & 2139095040u);
                                            if (_e8618_ == 2139095040u) {
                                                phi_16856_ = true;
                                            } else {
                                                phi_16856_ = (_e8618_ == 0u);
                                            }
                                            let _e8622_ = phi_16856_;
                                            let _e8625_ = scan_scratch[768];
                                            let _e8626_ = bitcast<u32>(_e8625_);
                                            let _e8627_ = (_e8626_ & 2139095040u);
                                            if (_e8627_ == 2139095040u) {
                                                phi_16874_ = true;
                                            } else {
                                                phi_16874_ = (_e8627_ == 0u);
                                            }
                                            let _e8631_ = phi_16874_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8635_ = (_e8515_ < _e104_);
                                                if _e8635_ {
                                                    if _e8635_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8515_] = vec4<f32>(bitcast<f32>(select(_e8599_, 0u, _e8604_)), bitcast<f32>(select(_e8608_, 0u, _e8613_)), bitcast<f32>(select(_e8617_, 0u, _e8622_)), bitcast<f32>(select(_e8626_, 0u, _e8631_)));
                                                }
                                            }
                                            let _e8638_ = (_e7097_ + 12u);
                                            let _e8639_ = bitcast<u32>(_e4148_);
                                            let _e8640_ = (_e8639_ & 2139095040u);
                                            if (_e8640_ == 2139095040u) {
                                                phi_16907_ = true;
                                            } else {
                                                phi_16907_ = (_e8640_ == 0u);
                                            }
                                            let _e8644_ = phi_16907_;
                                            let _e14418 = subgroupAdd(bitcast<f32>(select(_e8639_, 0u, _e8644_)));
                                            let _e14420 = subgroupAdd(0f);
                                            let _e14422 = subgroupAdd(0f);
                                            let _e14424 = subgroupAdd(0f);
                                            if _e7147_ {
                                                phi_16970_ = array<f32, 4>(_e14418, _e14420, _e14422, _e14424);
                                            } else {
                                                phi_16970_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8653_ = phi_16970_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8653_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8653_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8653_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8653_[3];
                                            workgroupBarrier();
                                            phi_17003_ = 128u;
                                            loop {
                                                let _e8659_ = phi_17003_;
                                                let _e8660_ = (_e8659_ > 0u);
                                                if _e8660_ {
                                                    if (_e7110_ < _e8659_) {
                                                        let _e8662_ = (_e7110_ + _e8659_);
                                                        if (_e8662_ < 1024u) {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8665_ = scan_scratch[_e8662_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8666_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8666_ + _e8665_);
                                                        let _e8668_ = (256u + _e8662_);
                                                        if (_e8668_ < 1024u) {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8671_ = scan_scratch[_e8668_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8672_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8672_ + _e8671_);
                                                        let _e8674_ = (512u + _e8662_);
                                                        if (_e8674_ < 1024u) {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8677_ = scan_scratch[_e8674_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8678_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8678_ + _e8677_);
                                                        let _e8680_ = (768u + _e8662_);
                                                        if (_e8680_ < 1024u) {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8683_ = scan_scratch[_e8680_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20292_ = true;
                                                            break;
                                                        }
                                                        let _e8684_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8684_ + _e8683_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17004_ = (_e8659_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17004_ = u32();
                                                }
                                                let _e8689_ = phi_17004_;
                                                phi_17003_ = _e8689_;
                                                phi_20292_ = _e8597_;
                                                if !(_e8660_) {
                                                    break;
                                                }
                                            }
                                            let _e8692_ = phi_20292_;
                                            if _e8692_ {
                                                break;
                                            }
                                            let _e8693_ = scan_scratch[0];
                                            let _e8694_ = bitcast<u32>(_e8693_);
                                            let _e8695_ = (_e8694_ & 2139095040u);
                                            if (_e8695_ == 2139095040u) {
                                                phi_17104_ = true;
                                            } else {
                                                phi_17104_ = (_e8695_ == 0u);
                                            }
                                            let _e8699_ = phi_17104_;
                                            let _e8702_ = scan_scratch[256];
                                            let _e8703_ = bitcast<u32>(_e8702_);
                                            let _e8704_ = (_e8703_ & 2139095040u);
                                            if (_e8704_ == 2139095040u) {
                                                phi_17122_ = true;
                                            } else {
                                                phi_17122_ = (_e8704_ == 0u);
                                            }
                                            let _e8708_ = phi_17122_;
                                            let _e8711_ = scan_scratch[512];
                                            let _e8712_ = bitcast<u32>(_e8711_);
                                            let _e8713_ = (_e8712_ & 2139095040u);
                                            if (_e8713_ == 2139095040u) {
                                                phi_17140_ = true;
                                            } else {
                                                phi_17140_ = (_e8713_ == 0u);
                                            }
                                            let _e8717_ = phi_17140_;
                                            let _e8720_ = scan_scratch[768];
                                            let _e8721_ = bitcast<u32>(_e8720_);
                                            let _e8722_ = (_e8721_ & 2139095040u);
                                            if (_e8722_ == 2139095040u) {
                                                phi_17158_ = true;
                                            } else {
                                                phi_17158_ = (_e8722_ == 0u);
                                            }
                                            let _e8726_ = phi_17158_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8730_ = (_e8638_ < _e104_);
                                                if _e8730_ {
                                                    if _e8730_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8638_] = vec4<f32>(bitcast<f32>(select(_e8694_, 0u, _e8699_)), bitcast<f32>(select(_e8703_, 0u, _e8708_)), bitcast<f32>(select(_e8712_, 0u, _e8717_)), bitcast<f32>(select(_e8721_, 0u, _e8726_)));
                                                }
                                            }
                                            phi_20328_ = _e8692_;
                                        } else {
                                            phi_20328_ = _e7771_;
                                        }
                                        let _e8734_ = phi_20328_;
                                        if (_e285_ == 0u) {
                                            let _e8736_ = (_e7097_ + 13u);
                                            let _e8741_ = bitcast<u32>(_e7094_.x);
                                            let _e8742_ = (_e8741_ & 2139095040u);
                                            if (_e8742_ == 2139095040u) {
                                                phi_17199_ = true;
                                            } else {
                                                phi_17199_ = (_e8742_ == 0u);
                                            }
                                            let _e8746_ = phi_17199_;
                                            let _e8749_ = bitcast<u32>(_e7094_.y);
                                            let _e8750_ = (_e8749_ & 2139095040u);
                                            if (_e8750_ == 2139095040u) {
                                                phi_17215_ = true;
                                            } else {
                                                phi_17215_ = (_e8750_ == 0u);
                                            }
                                            let _e8754_ = phi_17215_;
                                            let _e8757_ = bitcast<u32>(_e7094_.z);
                                            let _e8758_ = (_e8757_ & 2139095040u);
                                            if (_e8758_ == 2139095040u) {
                                                phi_17231_ = true;
                                            } else {
                                                phi_17231_ = (_e8758_ == 0u);
                                            }
                                            let _e8762_ = phi_17231_;
                                            let _e8765_ = bitcast<u32>(_e7094_.w);
                                            let _e8766_ = (_e8765_ & 2139095040u);
                                            if (_e8766_ == 2139095040u) {
                                                phi_17247_ = true;
                                            } else {
                                                phi_17247_ = (_e8766_ == 0u);
                                            }
                                            let _e8770_ = phi_17247_;
                                            let _e14628 = subgroupAdd(bitcast<f32>(select(_e8741_, 0u, _e8746_)));
                                            let _e14632 = subgroupAdd(bitcast<f32>(select(_e8749_, 0u, _e8754_)));
                                            let _e14636 = subgroupAdd(bitcast<f32>(select(_e8757_, 0u, _e8762_)));
                                            let _e14640 = subgroupAdd(bitcast<f32>(select(_e8765_, 0u, _e8770_)));
                                            if _e7147_ {
                                                phi_17262_ = array<f32, 4>(_e14628, _e14632, _e14636, _e14640);
                                            } else {
                                                phi_17262_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8779_ = phi_17262_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8779_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8779_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8779_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8779_[3];
                                            workgroupBarrier();
                                            phi_17295_ = 128u;
                                            loop {
                                                let _e8785_ = phi_17295_;
                                                let _e8786_ = (_e8785_ > 0u);
                                                if _e8786_ {
                                                    if (_e7110_ < _e8785_) {
                                                        let _e8788_ = (_e7110_ + _e8785_);
                                                        if (_e8788_ < 1024u) {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8791_ = scan_scratch[_e8788_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8792_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8792_ + _e8791_);
                                                        let _e8794_ = (256u + _e8788_);
                                                        if (_e8794_ < 1024u) {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8797_ = scan_scratch[_e8794_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8798_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8798_ + _e8797_);
                                                        let _e8800_ = (512u + _e8788_);
                                                        if (_e8800_ < 1024u) {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8803_ = scan_scratch[_e8800_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8804_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8804_ + _e8803_);
                                                        let _e8806_ = (768u + _e8788_);
                                                        if (_e8806_ < 1024u) {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8809_ = scan_scratch[_e8806_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20315_ = true;
                                                            break;
                                                        }
                                                        let _e8810_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8810_ + _e8809_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17296_ = (_e8785_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17296_ = u32();
                                                }
                                                let _e8815_ = phi_17296_;
                                                phi_17295_ = _e8815_;
                                                phi_20315_ = _e8734_;
                                                if !(_e8786_) {
                                                    break;
                                                }
                                            }
                                            let _e8818_ = phi_20315_;
                                            if _e8818_ {
                                                break;
                                            }
                                            let _e8819_ = scan_scratch[0];
                                            let _e8820_ = bitcast<u32>(_e8819_);
                                            let _e8821_ = (_e8820_ & 2139095040u);
                                            if (_e8821_ == 2139095040u) {
                                                phi_17396_ = true;
                                            } else {
                                                phi_17396_ = (_e8821_ == 0u);
                                            }
                                            let _e8825_ = phi_17396_;
                                            let _e8828_ = scan_scratch[256];
                                            let _e8829_ = bitcast<u32>(_e8828_);
                                            let _e8830_ = (_e8829_ & 2139095040u);
                                            if (_e8830_ == 2139095040u) {
                                                phi_17414_ = true;
                                            } else {
                                                phi_17414_ = (_e8830_ == 0u);
                                            }
                                            let _e8834_ = phi_17414_;
                                            let _e8837_ = scan_scratch[512];
                                            let _e8838_ = bitcast<u32>(_e8837_);
                                            let _e8839_ = (_e8838_ & 2139095040u);
                                            if (_e8839_ == 2139095040u) {
                                                phi_17432_ = true;
                                            } else {
                                                phi_17432_ = (_e8839_ == 0u);
                                            }
                                            let _e8843_ = phi_17432_;
                                            let _e8846_ = scan_scratch[768];
                                            let _e8847_ = bitcast<u32>(_e8846_);
                                            let _e8848_ = (_e8847_ & 2139095040u);
                                            if (_e8848_ == 2139095040u) {
                                                phi_17450_ = true;
                                            } else {
                                                phi_17450_ = (_e8848_ == 0u);
                                            }
                                            let _e8852_ = phi_17450_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8856_ = (_e8736_ < _e104_);
                                                if _e8856_ {
                                                    if _e8856_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8736_] = vec4<f32>(bitcast<f32>(select(_e8820_, 0u, _e8825_)), bitcast<f32>(select(_e8829_, 0u, _e8834_)), bitcast<f32>(select(_e8838_, 0u, _e8843_)), bitcast<f32>(select(_e8847_, 0u, _e8852_)));
                                                }
                                            }
                                            let _e8859_ = (_e7097_ + 14u);
                                            let _e8864_ = bitcast<u32>(_e7092_.x);
                                            let _e8865_ = (_e8864_ & 2139095040u);
                                            if (_e8865_ == 2139095040u) {
                                                phi_17487_ = true;
                                            } else {
                                                phi_17487_ = (_e8865_ == 0u);
                                            }
                                            let _e8869_ = phi_17487_;
                                            let _e8872_ = bitcast<u32>(_e7092_.y);
                                            let _e8873_ = (_e8872_ & 2139095040u);
                                            if (_e8873_ == 2139095040u) {
                                                phi_17503_ = true;
                                            } else {
                                                phi_17503_ = (_e8873_ == 0u);
                                            }
                                            let _e8877_ = phi_17503_;
                                            let _e8880_ = bitcast<u32>(_e7092_.z);
                                            let _e8881_ = (_e8880_ & 2139095040u);
                                            if (_e8881_ == 2139095040u) {
                                                phi_17519_ = true;
                                            } else {
                                                phi_17519_ = (_e8881_ == 0u);
                                            }
                                            let _e8885_ = phi_17519_;
                                            let _e8888_ = bitcast<u32>(_e7092_.w);
                                            let _e8889_ = (_e8888_ & 2139095040u);
                                            if (_e8889_ == 2139095040u) {
                                                phi_17535_ = true;
                                            } else {
                                                phi_17535_ = (_e8889_ == 0u);
                                            }
                                            let _e8893_ = phi_17535_;
                                            let _e14841 = subgroupAdd(bitcast<f32>(select(_e8864_, 0u, _e8869_)));
                                            let _e14845 = subgroupAdd(bitcast<f32>(select(_e8872_, 0u, _e8877_)));
                                            let _e14849 = subgroupAdd(bitcast<f32>(select(_e8880_, 0u, _e8885_)));
                                            let _e14853 = subgroupAdd(bitcast<f32>(select(_e8888_, 0u, _e8893_)));
                                            if _e7147_ {
                                                phi_17550_ = array<f32, 4>(_e14841, _e14845, _e14849, _e14853);
                                            } else {
                                                phi_17550_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e8902_ = phi_17550_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e8902_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e8902_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e8902_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e8902_[3];
                                            workgroupBarrier();
                                            phi_17583_ = 128u;
                                            loop {
                                                let _e8908_ = phi_17583_;
                                                let _e8909_ = (_e8908_ > 0u);
                                                if _e8909_ {
                                                    if (_e7110_ < _e8908_) {
                                                        let _e8911_ = (_e7110_ + _e8908_);
                                                        if (_e8911_ < 1024u) {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8914_ = scan_scratch[_e8911_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8915_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e8915_ + _e8914_);
                                                        let _e8917_ = (256u + _e8911_);
                                                        if (_e8917_ < 1024u) {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8920_ = scan_scratch[_e8917_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8921_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e8921_ + _e8920_);
                                                        let _e8923_ = (512u + _e8911_);
                                                        if (_e8923_ < 1024u) {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8926_ = scan_scratch[_e8923_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8927_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e8927_ + _e8926_);
                                                        let _e8929_ = (768u + _e8911_);
                                                        if (_e8929_ < 1024u) {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8932_ = scan_scratch[_e8929_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20339_ = true;
                                                            break;
                                                        }
                                                        let _e8933_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e8933_ + _e8932_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17584_ = (_e8908_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17584_ = u32();
                                                }
                                                let _e8938_ = phi_17584_;
                                                phi_17583_ = _e8938_;
                                                phi_20339_ = _e8818_;
                                                if !(_e8909_) {
                                                    break;
                                                }
                                            }
                                            let _e8941_ = phi_20339_;
                                            if _e8941_ {
                                                break;
                                            }
                                            let _e8942_ = scan_scratch[0];
                                            let _e8943_ = bitcast<u32>(_e8942_);
                                            let _e8944_ = (_e8943_ & 2139095040u);
                                            if (_e8944_ == 2139095040u) {
                                                phi_17684_ = true;
                                            } else {
                                                phi_17684_ = (_e8944_ == 0u);
                                            }
                                            let _e8948_ = phi_17684_;
                                            let _e8951_ = scan_scratch[256];
                                            let _e8952_ = bitcast<u32>(_e8951_);
                                            let _e8953_ = (_e8952_ & 2139095040u);
                                            if (_e8953_ == 2139095040u) {
                                                phi_17702_ = true;
                                            } else {
                                                phi_17702_ = (_e8953_ == 0u);
                                            }
                                            let _e8957_ = phi_17702_;
                                            let _e8960_ = scan_scratch[512];
                                            let _e8961_ = bitcast<u32>(_e8960_);
                                            let _e8962_ = (_e8961_ & 2139095040u);
                                            if (_e8962_ == 2139095040u) {
                                                phi_17720_ = true;
                                            } else {
                                                phi_17720_ = (_e8962_ == 0u);
                                            }
                                            let _e8966_ = phi_17720_;
                                            let _e8969_ = scan_scratch[768];
                                            let _e8970_ = bitcast<u32>(_e8969_);
                                            let _e8971_ = (_e8970_ & 2139095040u);
                                            if (_e8971_ == 2139095040u) {
                                                phi_17738_ = true;
                                            } else {
                                                phi_17738_ = (_e8971_ == 0u);
                                            }
                                            let _e8975_ = phi_17738_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e8979_ = (_e8859_ < _e104_);
                                                if _e8979_ {
                                                    if _e8979_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8859_] = vec4<f32>(bitcast<f32>(select(_e8943_, 0u, _e8948_)), bitcast<f32>(select(_e8952_, 0u, _e8957_)), bitcast<f32>(select(_e8961_, 0u, _e8966_)), bitcast<f32>(select(_e8970_, 0u, _e8975_)));
                                                }
                                            }
                                            let _e8982_ = (_e7097_ + 15u);
                                            let _e8987_ = bitcast<u32>(_e7090_.x);
                                            let _e8988_ = (_e8987_ & 2139095040u);
                                            if (_e8988_ == 2139095040u) {
                                                phi_17775_ = true;
                                            } else {
                                                phi_17775_ = (_e8988_ == 0u);
                                            }
                                            let _e8992_ = phi_17775_;
                                            let _e8995_ = bitcast<u32>(_e7090_.y);
                                            let _e8996_ = (_e8995_ & 2139095040u);
                                            if (_e8996_ == 2139095040u) {
                                                phi_17791_ = true;
                                            } else {
                                                phi_17791_ = (_e8996_ == 0u);
                                            }
                                            let _e9000_ = phi_17791_;
                                            let _e9003_ = bitcast<u32>(_e7090_.z);
                                            let _e9004_ = (_e9003_ & 2139095040u);
                                            if (_e9004_ == 2139095040u) {
                                                phi_17807_ = true;
                                            } else {
                                                phi_17807_ = (_e9004_ == 0u);
                                            }
                                            let _e9008_ = phi_17807_;
                                            let _e9011_ = bitcast<u32>(_e7090_.w);
                                            let _e9012_ = (_e9011_ & 2139095040u);
                                            if (_e9012_ == 2139095040u) {
                                                phi_17823_ = true;
                                            } else {
                                                phi_17823_ = (_e9012_ == 0u);
                                            }
                                            let _e9016_ = phi_17823_;
                                            let _e15054 = subgroupAdd(bitcast<f32>(select(_e8987_, 0u, _e8992_)));
                                            let _e15058 = subgroupAdd(bitcast<f32>(select(_e8995_, 0u, _e9000_)));
                                            let _e15062 = subgroupAdd(bitcast<f32>(select(_e9003_, 0u, _e9008_)));
                                            let _e15066 = subgroupAdd(bitcast<f32>(select(_e9011_, 0u, _e9016_)));
                                            if _e7147_ {
                                                phi_17838_ = array<f32, 4>(_e15054, _e15058, _e15062, _e15066);
                                            } else {
                                                phi_17838_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9025_ = phi_17838_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e9025_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e9025_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e9025_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e9025_[3];
                                            workgroupBarrier();
                                            phi_17871_ = 128u;
                                            loop {
                                                let _e9031_ = phi_17871_;
                                                let _e9032_ = (_e9031_ > 0u);
                                                if _e9032_ {
                                                    if (_e7110_ < _e9031_) {
                                                        let _e9034_ = (_e7110_ + _e9031_);
                                                        if (_e9034_ < 1024u) {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9037_ = scan_scratch[_e9034_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9038_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e9038_ + _e9037_);
                                                        let _e9040_ = (256u + _e9034_);
                                                        if (_e9040_ < 1024u) {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9043_ = scan_scratch[_e9040_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9044_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e9044_ + _e9043_);
                                                        let _e9046_ = (512u + _e9034_);
                                                        if (_e9046_ < 1024u) {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9049_ = scan_scratch[_e9046_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9050_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e9050_ + _e9049_);
                                                        let _e9052_ = (768u + _e9034_);
                                                        if (_e9052_ < 1024u) {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9055_ = scan_scratch[_e9052_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20362_ = true;
                                                            break;
                                                        }
                                                        let _e9056_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e9056_ + _e9055_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_17872_ = (_e9031_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_17872_ = u32();
                                                }
                                                let _e9061_ = phi_17872_;
                                                phi_17871_ = _e9061_;
                                                phi_20362_ = _e8941_;
                                                if !(_e9032_) {
                                                    break;
                                                }
                                            }
                                            let _e9064_ = phi_20362_;
                                            if _e9064_ {
                                                break;
                                            }
                                            let _e9065_ = scan_scratch[0];
                                            let _e9066_ = bitcast<u32>(_e9065_);
                                            let _e9067_ = (_e9066_ & 2139095040u);
                                            if (_e9067_ == 2139095040u) {
                                                phi_17972_ = true;
                                            } else {
                                                phi_17972_ = (_e9067_ == 0u);
                                            }
                                            let _e9071_ = phi_17972_;
                                            let _e9074_ = scan_scratch[256];
                                            let _e9075_ = bitcast<u32>(_e9074_);
                                            let _e9076_ = (_e9075_ & 2139095040u);
                                            if (_e9076_ == 2139095040u) {
                                                phi_17990_ = true;
                                            } else {
                                                phi_17990_ = (_e9076_ == 0u);
                                            }
                                            let _e9080_ = phi_17990_;
                                            let _e9083_ = scan_scratch[512];
                                            let _e9084_ = bitcast<u32>(_e9083_);
                                            let _e9085_ = (_e9084_ & 2139095040u);
                                            if (_e9085_ == 2139095040u) {
                                                phi_18008_ = true;
                                            } else {
                                                phi_18008_ = (_e9085_ == 0u);
                                            }
                                            let _e9089_ = phi_18008_;
                                            let _e9092_ = scan_scratch[768];
                                            let _e9093_ = bitcast<u32>(_e9092_);
                                            let _e9094_ = (_e9093_ & 2139095040u);
                                            if (_e9094_ == 2139095040u) {
                                                phi_18026_ = true;
                                            } else {
                                                phi_18026_ = (_e9094_ == 0u);
                                            }
                                            let _e9098_ = phi_18026_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e9102_ = (_e8982_ < _e104_);
                                                if _e9102_ {
                                                    if _e9102_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e8982_] = vec4<f32>(bitcast<f32>(select(_e9066_, 0u, _e9071_)), bitcast<f32>(select(_e9075_, 0u, _e9080_)), bitcast<f32>(select(_e9084_, 0u, _e9089_)), bitcast<f32>(select(_e9093_, 0u, _e9098_)));
                                                }
                                            }
                                            let _e9105_ = (_e7097_ + 16u);
                                            let _e9110_ = bitcast<u32>(_e7088_.x);
                                            let _e9111_ = (_e9110_ & 2139095040u);
                                            if (_e9111_ == 2139095040u) {
                                                phi_18063_ = true;
                                            } else {
                                                phi_18063_ = (_e9111_ == 0u);
                                            }
                                            let _e9115_ = phi_18063_;
                                            let _e9118_ = bitcast<u32>(_e7088_.y);
                                            let _e9119_ = (_e9118_ & 2139095040u);
                                            if (_e9119_ == 2139095040u) {
                                                phi_18079_ = true;
                                            } else {
                                                phi_18079_ = (_e9119_ == 0u);
                                            }
                                            let _e9123_ = phi_18079_;
                                            let _e9126_ = bitcast<u32>(_e7088_.z);
                                            let _e9127_ = (_e9126_ & 2139095040u);
                                            if (_e9127_ == 2139095040u) {
                                                phi_18095_ = true;
                                            } else {
                                                phi_18095_ = (_e9127_ == 0u);
                                            }
                                            let _e9131_ = phi_18095_;
                                            let _e9134_ = bitcast<u32>(_e7088_.w);
                                            let _e9135_ = (_e9134_ & 2139095040u);
                                            if (_e9135_ == 2139095040u) {
                                                phi_18111_ = true;
                                            } else {
                                                phi_18111_ = (_e9135_ == 0u);
                                            }
                                            let _e9139_ = phi_18111_;
                                            let _e15267 = subgroupAdd(bitcast<f32>(select(_e9110_, 0u, _e9115_)));
                                            let _e15271 = subgroupAdd(bitcast<f32>(select(_e9118_, 0u, _e9123_)));
                                            let _e15275 = subgroupAdd(bitcast<f32>(select(_e9126_, 0u, _e9131_)));
                                            let _e15279 = subgroupAdd(bitcast<f32>(select(_e9134_, 0u, _e9139_)));
                                            if _e7147_ {
                                                phi_18126_ = array<f32, 4>(_e15267, _e15271, _e15275, _e15279);
                                            } else {
                                                phi_18126_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9148_ = phi_18126_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e9148_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e9148_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e9148_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e9148_[3];
                                            workgroupBarrier();
                                            phi_18159_ = 128u;
                                            loop {
                                                let _e9154_ = phi_18159_;
                                                let _e9155_ = (_e9154_ > 0u);
                                                if _e9155_ {
                                                    if (_e7110_ < _e9154_) {
                                                        let _e9157_ = (_e7110_ + _e9154_);
                                                        if (_e9157_ < 1024u) {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9160_ = scan_scratch[_e9157_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9161_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e9161_ + _e9160_);
                                                        let _e9163_ = (256u + _e9157_);
                                                        if (_e9163_ < 1024u) {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9166_ = scan_scratch[_e9163_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9167_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e9167_ + _e9166_);
                                                        let _e9169_ = (512u + _e9157_);
                                                        if (_e9169_ < 1024u) {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9172_ = scan_scratch[_e9169_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9173_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e9173_ + _e9172_);
                                                        let _e9175_ = (768u + _e9157_);
                                                        if (_e9175_ < 1024u) {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9178_ = scan_scratch[_e9175_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20385_ = true;
                                                            break;
                                                        }
                                                        let _e9179_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e9179_ + _e9178_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18160_ = (_e9154_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18160_ = u32();
                                                }
                                                let _e9184_ = phi_18160_;
                                                phi_18159_ = _e9184_;
                                                phi_20385_ = _e9064_;
                                                if !(_e9155_) {
                                                    break;
                                                }
                                            }
                                            let _e9187_ = phi_20385_;
                                            if _e9187_ {
                                                break;
                                            }
                                            let _e9188_ = scan_scratch[0];
                                            let _e9189_ = bitcast<u32>(_e9188_);
                                            let _e9190_ = (_e9189_ & 2139095040u);
                                            if (_e9190_ == 2139095040u) {
                                                phi_18260_ = true;
                                            } else {
                                                phi_18260_ = (_e9190_ == 0u);
                                            }
                                            let _e9194_ = phi_18260_;
                                            let _e9197_ = scan_scratch[256];
                                            let _e9198_ = bitcast<u32>(_e9197_);
                                            let _e9199_ = (_e9198_ & 2139095040u);
                                            if (_e9199_ == 2139095040u) {
                                                phi_18278_ = true;
                                            } else {
                                                phi_18278_ = (_e9199_ == 0u);
                                            }
                                            let _e9203_ = phi_18278_;
                                            let _e9206_ = scan_scratch[512];
                                            let _e9207_ = bitcast<u32>(_e9206_);
                                            let _e9208_ = (_e9207_ & 2139095040u);
                                            if (_e9208_ == 2139095040u) {
                                                phi_18296_ = true;
                                            } else {
                                                phi_18296_ = (_e9208_ == 0u);
                                            }
                                            let _e9212_ = phi_18296_;
                                            let _e9215_ = scan_scratch[768];
                                            let _e9216_ = bitcast<u32>(_e9215_);
                                            let _e9217_ = (_e9216_ & 2139095040u);
                                            if (_e9217_ == 2139095040u) {
                                                phi_18314_ = true;
                                            } else {
                                                phi_18314_ = (_e9217_ == 0u);
                                            }
                                            let _e9221_ = phi_18314_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e9225_ = (_e9105_ < _e104_);
                                                if _e9225_ {
                                                    if _e9225_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9105_] = vec4<f32>(bitcast<f32>(select(_e9189_, 0u, _e9194_)), bitcast<f32>(select(_e9198_, 0u, _e9203_)), bitcast<f32>(select(_e9207_, 0u, _e9212_)), bitcast<f32>(select(_e9216_, 0u, _e9221_)));
                                                }
                                            }
                                            let _e9228_ = (_e7097_ + 17u);
                                            let _e9233_ = bitcast<u32>(_e7086_.x);
                                            let _e9234_ = (_e9233_ & 2139095040u);
                                            if (_e9234_ == 2139095040u) {
                                                phi_18351_ = true;
                                            } else {
                                                phi_18351_ = (_e9234_ == 0u);
                                            }
                                            let _e9238_ = phi_18351_;
                                            let _e9241_ = bitcast<u32>(_e7086_.y);
                                            let _e9242_ = (_e9241_ & 2139095040u);
                                            if (_e9242_ == 2139095040u) {
                                                phi_18367_ = true;
                                            } else {
                                                phi_18367_ = (_e9242_ == 0u);
                                            }
                                            let _e9246_ = phi_18367_;
                                            let _e9249_ = bitcast<u32>(_e7086_.z);
                                            let _e9250_ = (_e9249_ & 2139095040u);
                                            if (_e9250_ == 2139095040u) {
                                                phi_18383_ = true;
                                            } else {
                                                phi_18383_ = (_e9250_ == 0u);
                                            }
                                            let _e9254_ = phi_18383_;
                                            let _e9257_ = bitcast<u32>(_e7086_.w);
                                            let _e9258_ = (_e9257_ & 2139095040u);
                                            if (_e9258_ == 2139095040u) {
                                                phi_18399_ = true;
                                            } else {
                                                phi_18399_ = (_e9258_ == 0u);
                                            }
                                            let _e9262_ = phi_18399_;
                                            let _e15480 = subgroupAdd(bitcast<f32>(select(_e9233_, 0u, _e9238_)));
                                            let _e15484 = subgroupAdd(bitcast<f32>(select(_e9241_, 0u, _e9246_)));
                                            let _e15488 = subgroupAdd(bitcast<f32>(select(_e9249_, 0u, _e9254_)));
                                            let _e15492 = subgroupAdd(bitcast<f32>(select(_e9257_, 0u, _e9262_)));
                                            if _e7147_ {
                                                phi_18414_ = array<f32, 4>(_e15480, _e15484, _e15488, _e15492);
                                            } else {
                                                phi_18414_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9271_ = phi_18414_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e9271_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e9271_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e9271_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e9271_[3];
                                            workgroupBarrier();
                                            phi_18447_ = 128u;
                                            loop {
                                                let _e9277_ = phi_18447_;
                                                let _e9278_ = (_e9277_ > 0u);
                                                if _e9278_ {
                                                    if (_e7110_ < _e9277_) {
                                                        let _e9280_ = (_e7110_ + _e9277_);
                                                        if (_e9280_ < 1024u) {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9283_ = scan_scratch[_e9280_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9284_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e9284_ + _e9283_);
                                                        let _e9286_ = (256u + _e9280_);
                                                        if (_e9286_ < 1024u) {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9289_ = scan_scratch[_e9286_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9290_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e9290_ + _e9289_);
                                                        let _e9292_ = (512u + _e9280_);
                                                        if (_e9292_ < 1024u) {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9295_ = scan_scratch[_e9292_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9296_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e9296_ + _e9295_);
                                                        let _e9298_ = (768u + _e9280_);
                                                        if (_e9298_ < 1024u) {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9301_ = scan_scratch[_e9298_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20408_ = true;
                                                            break;
                                                        }
                                                        let _e9302_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e9302_ + _e9301_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18448_ = (_e9277_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18448_ = u32();
                                                }
                                                let _e9307_ = phi_18448_;
                                                phi_18447_ = _e9307_;
                                                phi_20408_ = _e9187_;
                                                if !(_e9278_) {
                                                    break;
                                                }
                                            }
                                            let _e9310_ = phi_20408_;
                                            if _e9310_ {
                                                break;
                                            }
                                            let _e9311_ = scan_scratch[0];
                                            let _e9312_ = bitcast<u32>(_e9311_);
                                            let _e9313_ = (_e9312_ & 2139095040u);
                                            if (_e9313_ == 2139095040u) {
                                                phi_18548_ = true;
                                            } else {
                                                phi_18548_ = (_e9313_ == 0u);
                                            }
                                            let _e9317_ = phi_18548_;
                                            let _e9320_ = scan_scratch[256];
                                            let _e9321_ = bitcast<u32>(_e9320_);
                                            let _e9322_ = (_e9321_ & 2139095040u);
                                            if (_e9322_ == 2139095040u) {
                                                phi_18566_ = true;
                                            } else {
                                                phi_18566_ = (_e9322_ == 0u);
                                            }
                                            let _e9326_ = phi_18566_;
                                            let _e9329_ = scan_scratch[512];
                                            let _e9330_ = bitcast<u32>(_e9329_);
                                            let _e9331_ = (_e9330_ & 2139095040u);
                                            if (_e9331_ == 2139095040u) {
                                                phi_18584_ = true;
                                            } else {
                                                phi_18584_ = (_e9331_ == 0u);
                                            }
                                            let _e9335_ = phi_18584_;
                                            let _e9338_ = scan_scratch[768];
                                            let _e9339_ = bitcast<u32>(_e9338_);
                                            let _e9340_ = (_e9339_ & 2139095040u);
                                            if (_e9340_ == 2139095040u) {
                                                phi_18602_ = true;
                                            } else {
                                                phi_18602_ = (_e9340_ == 0u);
                                            }
                                            let _e9344_ = phi_18602_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e9348_ = (_e9228_ < _e104_);
                                                if _e9348_ {
                                                    if _e9348_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9228_] = vec4<f32>(bitcast<f32>(select(_e9312_, 0u, _e9317_)), bitcast<f32>(select(_e9321_, 0u, _e9326_)), bitcast<f32>(select(_e9330_, 0u, _e9335_)), bitcast<f32>(select(_e9339_, 0u, _e9344_)));
                                                }
                                            }
                                            let _e9351_ = (_e7097_ + 18u);
                                            let _e9356_ = bitcast<u32>(_e7084_.x);
                                            let _e9357_ = (_e9356_ & 2139095040u);
                                            if (_e9357_ == 2139095040u) {
                                                phi_18639_ = true;
                                            } else {
                                                phi_18639_ = (_e9357_ == 0u);
                                            }
                                            let _e9361_ = phi_18639_;
                                            let _e9364_ = bitcast<u32>(_e7084_.y);
                                            let _e9365_ = (_e9364_ & 2139095040u);
                                            if (_e9365_ == 2139095040u) {
                                                phi_18655_ = true;
                                            } else {
                                                phi_18655_ = (_e9365_ == 0u);
                                            }
                                            let _e9369_ = phi_18655_;
                                            let _e9372_ = bitcast<u32>(_e7084_.z);
                                            let _e9373_ = (_e9372_ & 2139095040u);
                                            if (_e9373_ == 2139095040u) {
                                                phi_18671_ = true;
                                            } else {
                                                phi_18671_ = (_e9373_ == 0u);
                                            }
                                            let _e9377_ = phi_18671_;
                                            let _e9380_ = bitcast<u32>(_e7084_.w);
                                            let _e9381_ = (_e9380_ & 2139095040u);
                                            if (_e9381_ == 2139095040u) {
                                                phi_18687_ = true;
                                            } else {
                                                phi_18687_ = (_e9381_ == 0u);
                                            }
                                            let _e9385_ = phi_18687_;
                                            let _e15693 = subgroupAdd(bitcast<f32>(select(_e9356_, 0u, _e9361_)));
                                            let _e15697 = subgroupAdd(bitcast<f32>(select(_e9364_, 0u, _e9369_)));
                                            let _e15701 = subgroupAdd(bitcast<f32>(select(_e9372_, 0u, _e9377_)));
                                            let _e15705 = subgroupAdd(bitcast<f32>(select(_e9380_, 0u, _e9385_)));
                                            if _e7147_ {
                                                phi_18702_ = array<f32, 4>(_e15693, _e15697, _e15701, _e15705);
                                            } else {
                                                phi_18702_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            }
                                            let _e9394_ = phi_18702_;
                                            if _e7152_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7110_] = _e9394_[0];
                                            if _e7156_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7155_] = _e9394_[1];
                                            if _e7160_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7159_] = _e9394_[2];
                                            if _e7164_ {
                                            } else {
                                                break;
                                            }
                                            scan_scratch[_e7163_] = _e9394_[3];
                                            workgroupBarrier();
                                            phi_18735_ = 128u;
                                            loop {
                                                let _e9400_ = phi_18735_;
                                                let _e9401_ = (_e9400_ > 0u);
                                                if _e9401_ {
                                                    if (_e7110_ < _e9400_) {
                                                        let _e9403_ = (_e7110_ + _e9400_);
                                                        if (_e9403_ < 1024u) {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9406_ = scan_scratch[_e9403_];
                                                        if _e7152_ {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9407_ = scan_scratch[_e7110_];
                                                        scan_scratch[_e7110_] = (_e9407_ + _e9406_);
                                                        let _e9409_ = (256u + _e9403_);
                                                        if (_e9409_ < 1024u) {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9412_ = scan_scratch[_e9409_];
                                                        if _e7156_ {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9413_ = scan_scratch[_e7155_];
                                                        scan_scratch[_e7155_] = (_e9413_ + _e9412_);
                                                        let _e9415_ = (512u + _e9403_);
                                                        if (_e9415_ < 1024u) {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9418_ = scan_scratch[_e9415_];
                                                        if _e7160_ {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9419_ = scan_scratch[_e7159_];
                                                        scan_scratch[_e7159_] = (_e9419_ + _e9418_);
                                                        let _e9421_ = (768u + _e9403_);
                                                        if (_e9421_ < 1024u) {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9424_ = scan_scratch[_e9421_];
                                                        if _e7164_ {
                                                        } else {
                                                            phi_20431_ = true;
                                                            break;
                                                        }
                                                        let _e9425_ = scan_scratch[_e7163_];
                                                        scan_scratch[_e7163_] = (_e9425_ + _e9424_);
                                                    }
                                                    workgroupBarrier();
                                                    phi_18736_ = (_e9400_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_18736_ = u32();
                                                }
                                                let _e9430_ = phi_18736_;
                                                phi_18735_ = _e9430_;
                                                phi_20431_ = _e9310_;
                                                if !(_e9401_) {
                                                    break;
                                                }
                                            }
                                            let _e9433_ = phi_20431_;
                                            if _e9433_ {
                                                break;
                                            }
                                            let _e9434_ = scan_scratch[0];
                                            let _e9435_ = bitcast<u32>(_e9434_);
                                            let _e9436_ = (_e9435_ & 2139095040u);
                                            if (_e9436_ == 2139095040u) {
                                                phi_18836_ = true;
                                            } else {
                                                phi_18836_ = (_e9436_ == 0u);
                                            }
                                            let _e9440_ = phi_18836_;
                                            let _e9443_ = scan_scratch[256];
                                            let _e9444_ = bitcast<u32>(_e9443_);
                                            let _e9445_ = (_e9444_ & 2139095040u);
                                            if (_e9445_ == 2139095040u) {
                                                phi_18854_ = true;
                                            } else {
                                                phi_18854_ = (_e9445_ == 0u);
                                            }
                                            let _e9449_ = phi_18854_;
                                            let _e9452_ = scan_scratch[512];
                                            let _e9453_ = bitcast<u32>(_e9452_);
                                            let _e9454_ = (_e9453_ & 2139095040u);
                                            if (_e9454_ == 2139095040u) {
                                                phi_18872_ = true;
                                            } else {
                                                phi_18872_ = (_e9454_ == 0u);
                                            }
                                            let _e9458_ = phi_18872_;
                                            let _e9461_ = scan_scratch[768];
                                            let _e9462_ = bitcast<u32>(_e9461_);
                                            let _e9463_ = (_e9462_ & 2139095040u);
                                            if (_e9463_ == 2139095040u) {
                                                phi_18890_ = true;
                                            } else {
                                                phi_18890_ = (_e9463_ == 0u);
                                            }
                                            let _e9467_ = phi_18890_;
                                            workgroupBarrier();
                                            if _e7241_ {
                                                let _e9471_ = (_e9351_ < _e104_);
                                                if _e9471_ {
                                                    if _e9471_ {
                                                    } else {
                                                        break;
                                                    }
                                                    param_grads.member[_e9351_] = vec4<f32>(bitcast<f32>(select(_e9435_, 0u, _e9440_)), bitcast<f32>(select(_e9444_, 0u, _e9449_)), bitcast<f32>(select(_e9453_, 0u, _e9458_)), bitcast<f32>(select(_e9462_, 0u, _e9467_)));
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
fn strip_lm_adj_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    sg_lid_1_ = sg_lid;
    function_();
    return;
}
