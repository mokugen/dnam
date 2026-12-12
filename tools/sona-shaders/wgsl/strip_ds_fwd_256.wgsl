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

struct type_20_ {
    member: f32,
    member_1_: f32,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
}

struct type_22_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(2) 
var<storage> p_carrier: type_6_;
@group(0) @binding(3) 
var<storage> cell_params: type_6_;
var<workgroup> scan_scratch: array<f32, 512>;
var<workgroup> halo: array<f32, 4>;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(5) 
var<storage, read_write> y_s_outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> e_outputs: type_6_;

fn function_() {
    var phi_246_: vec4<f32>;
    var phi_259_: vec4<f32>;
    var phi_272_: vec4<f32>;
    var phi_285_: vec4<f32>;
    var phi_298_: vec4<f32>;
    var phi_311_: vec4<f32>;
    var phi_324_: vec4<f32>;
    var phi_337_: vec4<f32>;
    var phi_350_: vec4<f32>;
    var phi_363_: vec4<f32>;
    var phi_376_: vec4<f32>;
    var phi_389_: vec4<f32>;
    var phi_402_: vec4<f32>;
    var phi_415_: vec4<f32>;
    var phi_428_: vec4<f32>;
    var phi_469_: vec4<f32>;
    var phi_482_: vec4<f32>;
    var phi_495_: vec4<f32>;
    var phi_508_: vec4<f32>;
    var phi_521_: vec4<f32>;
    var phi_534_: vec4<f32>;
    var phi_547_: vec4<f32>;
    var phi_560_: vec4<f32>;
    var phi_9439_: bool;
    var phi_562_: vec4<f32>;
    var phi_565_: vec4<f32>;
    var phi_567_: vec4<f32>;
    var phi_569_: vec4<f32>;
    var phi_571_: vec4<f32>;
    var phi_573_: vec4<f32>;
    var phi_575_: vec4<f32>;
    var phi_577_: vec4<f32>;
    var phi_579_: u32;
    var phi_600_: u32;
    var phi_622_: bool;
    var phi_639_: bool;
    var phi_656_: bool;
    var phi_673_: bool;
    var phi_702_: bool;
    var phi_719_: bool;
    var phi_736_: bool;
    var phi_753_: bool;
    var phi_782_: bool;
    var phi_799_: bool;
    var phi_816_: bool;
    var phi_833_: bool;
    var phi_862_: bool;
    var phi_879_: bool;
    var phi_896_: bool;
    var phi_913_: bool;
    var phi_942_: bool;
    var phi_959_: bool;
    var phi_976_: bool;
    var phi_993_: bool;
    var phi_1022_: bool;
    var phi_1039_: bool;
    var phi_1056_: bool;
    var phi_1073_: bool;
    var phi_1102_: bool;
    var phi_1119_: bool;
    var phi_1136_: bool;
    var phi_1153_: bool;
    var phi_1182_: bool;
    var phi_1199_: bool;
    var phi_1216_: bool;
    var phi_1233_: bool;
    var phi_1267_: vec4<f32>;
    var phi_1268_: vec4<f32>;
    var phi_1287_: vec4<f32>;
    var phi_1288_: vec4<f32>;
    var phi_1289_: vec4<f32>;
    var phi_1312_: vec4<f32>;
    var phi_1313_: vec4<f32>;
    var phi_1315_: vec4<f32>;
    var phi_1316_: bool;
    var phi_1342_: vec4<f32>;
    var phi_1343_: vec4<f32>;
    var phi_1344_: vec4<f32>;
    var phi_1346_: vec4<f32>;
    var phi_1347_: bool;
    var phi_9350_: bool;
    var phi_1353_: vec4<f32>;
    var phi_1356_: vec4<f32>;
    var phi_1358_: vec4<f32>;
    var phi_1360_: vec4<f32>;
    var phi_1362_: vec4<f32>;
    var phi_1364_: vec4<f32>;
    var phi_1366_: vec4<f32>;
    var phi_1368_: vec4<f32>;
    var phi_1370_: vec4<f32>;
    var phi_1372_: vec4<f32>;
    var phi_1374_: vec4<f32>;
    var phi_1376_: vec4<f32>;
    var phi_1378_: u32;
    var phi_1396_: f32;
    var phi_1513_: bool;
    var phi_1519_: f32;
    var phi_1520_: f32;
    var phi_1461_: f32;
    var phi_1462_: f32;
    var phi_1521_: f32;
    var phi_1532_: f32;
    var phi_1650_: bool;
    var phi_1656_: f32;
    var phi_1657_: f32;
    var phi_1598_: f32;
    var phi_1599_: f32;
    var phi_1658_: f32;
    var phi_1669_: f32;
    var phi_1786_: bool;
    var phi_1792_: f32;
    var phi_1793_: f32;
    var phi_1734_: f32;
    var phi_1735_: f32;
    var phi_1794_: f32;
    var phi_1805_: f32;
    var phi_1922_: bool;
    var phi_1928_: f32;
    var phi_1929_: f32;
    var phi_1870_: f32;
    var phi_1871_: f32;
    var phi_1930_: f32;
    var phi_1941_: f32;
    var phi_2058_: bool;
    var phi_2064_: f32;
    var phi_2065_: f32;
    var phi_2006_: f32;
    var phi_2007_: f32;
    var phi_2066_: f32;
    var phi_2077_: f32;
    var phi_2194_: bool;
    var phi_2200_: f32;
    var phi_2201_: f32;
    var phi_2142_: f32;
    var phi_2143_: f32;
    var phi_2202_: f32;
    var phi_2213_: f32;
    var phi_2330_: bool;
    var phi_2336_: f32;
    var phi_2337_: f32;
    var phi_2278_: f32;
    var phi_2279_: f32;
    var phi_2338_: f32;
    var phi_2349_: f32;
    var phi_2466_: bool;
    var phi_2472_: f32;
    var phi_2473_: f32;
    var phi_2414_: f32;
    var phi_2415_: f32;
    var phi_2474_: f32;
    var phi_2485_: f32;
    var phi_2602_: bool;
    var phi_2608_: f32;
    var phi_2609_: f32;
    var phi_2550_: f32;
    var phi_2551_: f32;
    var phi_2610_: f32;
    var phi_2621_: f32;
    var phi_2739_: bool;
    var phi_2745_: f32;
    var phi_2746_: f32;
    var phi_2687_: f32;
    var phi_2688_: f32;
    var phi_2747_: f32;
    var phi_2758_: f32;
    var phi_2876_: bool;
    var phi_2882_: f32;
    var phi_2883_: f32;
    var phi_2824_: f32;
    var phi_2825_: f32;
    var phi_2884_: f32;
    var phi_2895_: f32;
    var phi_3012_: bool;
    var phi_3018_: f32;
    var phi_3019_: f32;
    var phi_2960_: f32;
    var phi_2961_: f32;
    var phi_3020_: f32;
    var phi_3031_: f32;
    var phi_3149_: bool;
    var phi_3155_: f32;
    var phi_3156_: f32;
    var phi_3097_: f32;
    var phi_3098_: f32;
    var phi_3157_: f32;
    var phi_3168_: f32;
    var phi_3285_: bool;
    var phi_3291_: f32;
    var phi_3292_: f32;
    var phi_3233_: f32;
    var phi_3234_: f32;
    var phi_3293_: f32;
    var phi_3304_: f32;
    var phi_3421_: bool;
    var phi_3427_: f32;
    var phi_3428_: f32;
    var phi_3369_: f32;
    var phi_3370_: f32;
    var phi_3429_: f32;
    var phi_3443_: f32;
    var phi_3561_: bool;
    var phi_3567_: f32;
    var phi_3568_: f32;
    var phi_3509_: f32;
    var phi_3510_: f32;
    var phi_3569_: f32;
    var phi_3570_: f32;
    var phi_3587_: f32;
    var phi_3705_: bool;
    var phi_3711_: f32;
    var phi_3712_: f32;
    var phi_3653_: f32;
    var phi_3654_: f32;
    var phi_3713_: f32;
    var phi_3714_: f32;
    var phi_3715_: f32;
    var phi_8893_: bool;
    var phi_8908_: bool;
    var phi_3797_: bool;
    var phi_8923_: bool;
    var phi_8938_: bool;
    var phi_3882_: bool;
    var phi_3900_: f32;
    var phi_3901_: f32;
    var phi_3902_: f32;
    var phi_3903_: f32;
    var phi_3914_: f32;
    var phi_3925_: f32;
    var phi_3936_: f32;
    var phi_3947_: f32;
    var phi_3958_: f32;
    var phi_3969_: type_20_;
    var phi_3988_: u32;
    var phi_3991_: type_20_;
    var phi_4029_: type_20_;
    var phi_3989_: u32;
    var phi_3992_: type_20_;
    var phi_9243_: bool;
    var local: type_20_;
    var local_1_: type_20_;
    var phi_4063_: bool;
    var phi_4078_: u32;
    var phi_4106_: bool;
    var phi_4112_: f32;
    var phi_4230_: bool;
    var phi_4236_: f32;
    var phi_4237_: f32;
    var phi_4178_: f32;
    var phi_4179_: f32;
    var phi_4238_: f32;
    var phi_4356_: bool;
    var phi_4362_: f32;
    var phi_4363_: f32;
    var phi_4304_: f32;
    var phi_4305_: f32;
    var phi_4364_: f32;
    var phi_4485_: bool;
    var phi_4491_: f32;
    var phi_4492_: f32;
    var phi_4433_: f32;
    var phi_4434_: f32;
    var phi_4493_: f32;
    var phi_4610_: bool;
    var phi_4616_: f32;
    var phi_4617_: f32;
    var phi_4558_: f32;
    var phi_4559_: f32;
    var phi_4618_: f32;
    var phi_4656_: u32;
    var phi_4677_: f32;
    var phi_4678_: f32;
    var phi_4679_: f32;
    var phi_4680_: bool;
    var phi_4809_: bool;
    var phi_4815_: f32;
    var phi_4816_: f32;
    var phi_4757_: f32;
    var phi_4758_: f32;
    var phi_4817_: f32;
    var phi_4971_: bool;
    var phi_4977_: f32;
    var phi_4978_: f32;
    var phi_4919_: f32;
    var phi_4920_: f32;
    var phi_4979_: f32;
    var phi_4980_: f32;
    var phi_5098_: bool;
    var phi_5104_: f32;
    var phi_5105_: f32;
    var phi_5046_: f32;
    var phi_5047_: f32;
    var phi_5106_: f32;
    var phi_5141_: u32;
    var phi_5142_: u32;
    var phi_5277_: bool;
    var phi_5283_: f32;
    var phi_5284_: f32;
    var phi_5225_: f32;
    var phi_5226_: f32;
    var phi_5285_: f32;
    var phi_5327_: f32;
    var phi_5344_: f32;
    var phi_5358_: f32;
    var phi_5373_: f32;
    var phi_8953_: bool;
    var phi_8968_: bool;
    var phi_8983_: bool;
    var phi_5579_: f32;
    var phi_5580_: f32;
    var phi_8998_: bool;
    var phi_9013_: bool;
    var phi_9028_: bool;
    var phi_9043_: bool;
    var phi_9058_: bool;
    var phi_5775_: f32;
    var phi_9077_: f32;
    var phi_9092_: f32;
    var phi_5792_: bool;
    var phi_5799_: type_21_;
    var phi_5800_: type_21_;
    var phi_5801_: bool;
    var phi_5806_: type_21_;
    var phi_5735_: bool;
    var phi_5807_: type_21_;
    var phi_5808_: type_21_;
    var phi_5809_: bool;
    var phi_5813_: type_21_;
    var phi_5814_: type_21_;
    var phi_5815_: bool;
    var phi_5819_: type_21_;
    var phi_5825_: f32;
    var phi_5838_: bool;
    var phi_5844_: f32;
    var phi_5951_: bool;
    var phi_5957_: f32;
    var phi_5868_: bool;
    var phi_5890_: f32;
    var phi_5904_: f32;
    var phi_5924_: bool;
    var phi_5930_: f32;
    var phi_5959_: type_22_;
    var phi_5976_: vec4<f32>;
    var phi_5987_: vec4<f32>;
    var phi_5998_: vec4<f32>;
    var phi_6009_: vec4<f32>;
    var phi_6020_: vec4<f32>;
    var phi_6031_: vec4<f32>;
    var phi_6045_: f32;
    var phi_6056_: f32;
    var phi_6067_: f32;
    var phi_6078_: f32;
    var phi_6089_: f32;
    var phi_6100_: type_20_;
    var phi_6119_: u32;
    var phi_6122_: type_20_;
    var phi_6160_: type_20_;
    var phi_6120_: u32;
    var phi_6123_: type_20_;
    var phi_9708_: bool;
    var local_2_: type_20_;
    var local_3_: type_20_;
    var phi_6194_: bool;
    var phi_6209_: u32;
    var phi_6237_: bool;
    var phi_6243_: f32;
    var phi_6361_: bool;
    var phi_6367_: f32;
    var phi_6368_: f32;
    var phi_6309_: f32;
    var phi_6310_: f32;
    var phi_6369_: f32;
    var phi_6487_: bool;
    var phi_6493_: f32;
    var phi_6494_: f32;
    var phi_6435_: f32;
    var phi_6436_: f32;
    var phi_6495_: f32;
    var phi_6616_: bool;
    var phi_6622_: f32;
    var phi_6623_: f32;
    var phi_6564_: f32;
    var phi_6565_: f32;
    var phi_6624_: f32;
    var phi_6741_: bool;
    var phi_6747_: f32;
    var phi_6748_: f32;
    var phi_6689_: f32;
    var phi_6690_: f32;
    var phi_6749_: f32;
    var phi_6787_: u32;
    var phi_6808_: f32;
    var phi_6809_: f32;
    var phi_6810_: f32;
    var phi_6811_: bool;
    var phi_6940_: bool;
    var phi_6946_: f32;
    var phi_6947_: f32;
    var phi_6888_: f32;
    var phi_6889_: f32;
    var phi_6948_: f32;
    var phi_7102_: bool;
    var phi_7108_: f32;
    var phi_7109_: f32;
    var phi_7050_: f32;
    var phi_7051_: f32;
    var phi_7110_: f32;
    var phi_7111_: f32;
    var phi_7229_: bool;
    var phi_7235_: f32;
    var phi_7236_: f32;
    var phi_7177_: f32;
    var phi_7178_: f32;
    var phi_7237_: f32;
    var phi_7272_: u32;
    var phi_7273_: u32;
    var phi_7408_: bool;
    var phi_7414_: f32;
    var phi_7415_: f32;
    var phi_7356_: f32;
    var phi_7357_: f32;
    var phi_7416_: f32;
    var phi_7458_: f32;
    var phi_7475_: f32;
    var phi_7489_: f32;
    var phi_7504_: f32;
    var phi_9103_: bool;
    var phi_9118_: bool;
    var phi_9133_: bool;
    var phi_7710_: f32;
    var phi_7711_: f32;
    var phi_9148_: bool;
    var phi_9163_: bool;
    var phi_9178_: bool;
    var phi_9193_: bool;
    var phi_9208_: bool;
    var phi_7906_: f32;
    var phi_9227_: f32;
    var phi_9242_: f32;
    var phi_7923_: bool;
    var phi_7930_: type_21_;
    var phi_7931_: type_21_;
    var phi_7932_: bool;
    var phi_7937_: type_21_;
    var phi_7866_: bool;
    var phi_7938_: type_21_;
    var phi_7939_: type_21_;
    var phi_7940_: bool;
    var phi_7944_: type_21_;
    var phi_7945_: type_21_;
    var phi_7946_: bool;
    var phi_7950_: type_21_;
    var phi_7956_: f32;
    var phi_7969_: bool;
    var phi_7975_: f32;
    var phi_8082_: bool;
    var phi_8088_: f32;
    var phi_7999_: bool;
    var phi_8021_: f32;
    var phi_8035_: f32;
    var phi_8055_: bool;
    var phi_8061_: f32;
    var phi_8090_: type_22_;
    var phi_8107_: vec4<f32>;
    var phi_8118_: vec4<f32>;
    var phi_8129_: vec4<f32>;
    var phi_8140_: vec4<f32>;
    var phi_8151_: vec4<f32>;
    var phi_8162_: vec4<f32>;
    var phi_9958_: bool;
    var phi_8163_: vec4<f32>;
    var phi_8164_: vec4<f32>;
    var phi_8165_: vec4<f32>;
    var phi_8166_: vec4<f32>;
    var phi_8167_: vec4<f32>;
    var phi_8168_: vec4<f32>;
    var phi_9957_: bool;
    var phi_1354_: vec4<f32>;
    var phi_1357_: vec4<f32>;
    var phi_1359_: vec4<f32>;
    var phi_1361_: vec4<f32>;
    var phi_1363_: vec4<f32>;
    var phi_1365_: vec4<f32>;
    var phi_1367_: vec4<f32>;
    var phi_1369_: vec4<f32>;
    var phi_1371_: vec4<f32>;
    var phi_1373_: vec4<f32>;
    var phi_1375_: vec4<f32>;
    var phi_1377_: vec4<f32>;
    var phi_1379_: u32;
    var phi_9956_: bool;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_10198_: bool;
    var phi_563_: vec4<f32>;
    var phi_566_: vec4<f32>;
    var phi_568_: vec4<f32>;
    var phi_570_: vec4<f32>;
    var phi_572_: vec4<f32>;
    var phi_574_: vec4<f32>;
    var phi_576_: vec4<f32>;
    var phi_578_: vec4<f32>;
    var phi_580_: u32;
    var phi_10197_: bool;
    var local_8_: vec4<f32>;
    var phi_8236_: bool;
    var local_9_: vec4<f32>;
    var phi_8253_: bool;
    var local_10_: vec4<f32>;
    var phi_8270_: bool;
    var local_11_: vec4<f32>;
    var phi_8287_: bool;
    var local_12_: vec4<f32>;
    var phi_8316_: bool;
    var local_13_: vec4<f32>;
    var phi_8333_: bool;
    var local_14_: vec4<f32>;
    var phi_8350_: bool;
    var local_15_: vec4<f32>;
    var phi_8367_: bool;
    var local_16_: vec4<f32>;
    var phi_8396_: bool;
    var local_17_: vec4<f32>;
    var phi_8413_: bool;
    var local_18_: vec4<f32>;
    var phi_8430_: bool;
    var local_19_: vec4<f32>;
    var phi_8447_: bool;
    var local_20_: vec4<f32>;
    var phi_8476_: bool;
    var local_21_: vec4<f32>;
    var phi_8493_: bool;
    var local_22_: vec4<f32>;
    var phi_8510_: bool;
    var local_23_: vec4<f32>;
    var phi_8527_: bool;
    var local_24_: vec4<f32>;
    var phi_8556_: bool;
    var local_25_: vec4<f32>;
    var phi_8573_: bool;
    var local_26_: vec4<f32>;
    var phi_8590_: bool;
    var local_27_: vec4<f32>;
    var phi_8607_: bool;
    var local_28_: vec4<f32>;
    var phi_8636_: bool;
    var local_29_: vec4<f32>;
    var phi_8653_: bool;
    var local_30_: vec4<f32>;
    var phi_8670_: bool;
    var local_31_: vec4<f32>;
    var phi_8687_: bool;
    var local_32_: vec4<f32>;
    var phi_8716_: bool;
    var local_33_: vec4<f32>;
    var phi_8733_: bool;
    var local_34_: vec4<f32>;
    var phi_8750_: bool;
    var local_35_: vec4<f32>;
    var phi_8767_: bool;
    var local_36_: vec4<f32>;
    var phi_8796_: bool;
    var local_37_: vec4<f32>;
    var phi_8813_: bool;
    var local_38_: vec4<f32>;
    var phi_8830_: bool;
    var local_39_: vec4<f32>;
    var phi_8847_: bool;
    var local_40_: vec4<f32>;
    var local_41_: vec4<f32>;
    var local_42_: vec4<f32>;
    var local_43_: vec4<f32>;
    var local_44_: vec4<f32>;
    var local_45_: vec4<f32>;
    var local_46_: vec4<f32>;
    var local_47_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e117_ = wg_id_1_;
            let _e118_ = local_id_1_;
            let _e120_ = arrayLength((&inputs.member));
            let _e122_ = arrayLength((&p_carrier.member));
            let _e124_ = arrayLength((&cell_params.member));
            let _e126_ = arrayLength((&tile_checkpoints.member));
            let _e128_ = arrayLength((&y_s_outputs.member));
            let _e130_ = arrayLength((&e_outputs.member));
            let _e132_ = (_e118_.x & 255u);
            let _e137_ = uniforms.member.member_2_;
            let _e140_ = uniforms.member.member_3_;
            let _e143_ = uniforms.member.member;
            let _e146_ = uniforms.member.member_1_;
            if (_e117_.y >= _e137_) {
            } else {
                if (_e117_.z >= _e140_) {
                } else {
                    if (_e146_ == 0u) {
                    } else {
                        if (_e143_ == 0u) {
                        } else {
                            let _e152_ = ((_e117_.z * _e137_) + _e117_.y);
                            let _e155_ = uniforms.member.member_6_;
                            let _e157_ = ((_e155_ & 1u) != 0u);
                            let _e159_ = ((_e155_ & 2u) != 0u);
                            let _e161_ = ((_e155_ & 4u) != 0u);
                            let _e163_ = (_e152_ * 16u);
                            let _e164_ = (_e163_ < _e124_);
                            if _e164_ {
                                if _e164_ {
                                } else {
                                    break;
                                }
                                let _e167_ = cell_params.member[_e163_];
                                phi_246_ = _e167_;
                            } else {
                                phi_246_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e169_ = phi_246_;
                            let _e170_ = (_e163_ + 1u);
                            let _e171_ = (_e170_ < _e124_);
                            if _e171_ {
                                if _e171_ {
                                } else {
                                    break;
                                }
                                let _e174_ = cell_params.member[_e170_];
                                phi_259_ = _e174_;
                            } else {
                                phi_259_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e176_ = phi_259_;
                            let _e177_ = (_e163_ + 2u);
                            let _e178_ = (_e177_ < _e124_);
                            if _e178_ {
                                if _e178_ {
                                } else {
                                    break;
                                }
                                let _e181_ = cell_params.member[_e177_];
                                phi_272_ = _e181_;
                            } else {
                                phi_272_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e183_ = phi_272_;
                            let _e184_ = (_e163_ + 3u);
                            let _e185_ = (_e184_ < _e124_);
                            if _e185_ {
                                if _e185_ {
                                } else {
                                    break;
                                }
                                let _e188_ = cell_params.member[_e184_];
                                phi_285_ = _e188_;
                            } else {
                                phi_285_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e190_ = phi_285_;
                            let _e191_ = (_e163_ + 4u);
                            let _e192_ = (_e191_ < _e124_);
                            if _e192_ {
                                if _e192_ {
                                } else {
                                    break;
                                }
                                let _e195_ = cell_params.member[_e191_];
                                phi_298_ = _e195_;
                            } else {
                                phi_298_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e197_ = phi_298_;
                            let _e198_ = (_e163_ + 5u);
                            let _e199_ = (_e198_ < _e124_);
                            if _e199_ {
                                if _e199_ {
                                } else {
                                    break;
                                }
                                let _e202_ = cell_params.member[_e198_];
                                phi_311_ = _e202_;
                            } else {
                                phi_311_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e204_ = phi_311_;
                            let _e205_ = (_e163_ + 6u);
                            let _e206_ = (_e205_ < _e124_);
                            if _e206_ {
                                if _e206_ {
                                } else {
                                    break;
                                }
                                let _e209_ = cell_params.member[_e205_];
                                phi_324_ = _e209_;
                            } else {
                                phi_324_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e211_ = phi_324_;
                            let _e212_ = (_e163_ + 7u);
                            let _e213_ = (_e212_ < _e124_);
                            if _e213_ {
                                if _e213_ {
                                } else {
                                    break;
                                }
                                let _e216_ = cell_params.member[_e212_];
                                phi_337_ = _e216_;
                            } else {
                                phi_337_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e218_ = phi_337_;
                            let _e219_ = (_e163_ + 8u);
                            let _e220_ = (_e219_ < _e124_);
                            if _e220_ {
                                if _e220_ {
                                } else {
                                    break;
                                }
                                let _e223_ = cell_params.member[_e219_];
                                phi_350_ = _e223_;
                            } else {
                                phi_350_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e225_ = phi_350_;
                            let _e226_ = (_e163_ + 9u);
                            let _e227_ = (_e226_ < _e124_);
                            if _e227_ {
                                if _e227_ {
                                } else {
                                    break;
                                }
                                let _e230_ = cell_params.member[_e226_];
                                phi_363_ = _e230_;
                            } else {
                                phi_363_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e232_ = phi_363_;
                            let _e233_ = (_e163_ + 10u);
                            let _e234_ = (_e233_ < _e124_);
                            if _e234_ {
                                if _e234_ {
                                } else {
                                    break;
                                }
                                let _e237_ = cell_params.member[_e233_];
                                phi_376_ = _e237_;
                            } else {
                                phi_376_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e239_ = phi_376_;
                            let _e240_ = (_e163_ + 11u);
                            let _e241_ = (_e240_ < _e124_);
                            if _e241_ {
                                if _e241_ {
                                } else {
                                    break;
                                }
                                let _e244_ = cell_params.member[_e240_];
                                phi_389_ = _e244_;
                            } else {
                                phi_389_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e246_ = phi_389_;
                            let _e247_ = (_e163_ + 12u);
                            let _e248_ = (_e247_ < _e124_);
                            if _e248_ {
                                if _e248_ {
                                } else {
                                    break;
                                }
                                let _e251_ = cell_params.member[_e247_];
                                phi_402_ = _e251_;
                            } else {
                                phi_402_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e253_ = phi_402_;
                            let _e254_ = (_e163_ + 13u);
                            let _e255_ = (_e254_ < _e124_);
                            if _e255_ {
                                if _e255_ {
                                } else {
                                    break;
                                }
                                let _e258_ = cell_params.member[_e254_];
                                phi_415_ = _e258_;
                            } else {
                                phi_415_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e260_ = phi_415_;
                            let _e261_ = (_e163_ + 14u);
                            let _e262_ = (_e261_ < _e124_);
                            if _e262_ {
                                if _e262_ {
                                } else {
                                    break;
                                }
                                let _e265_ = cell_params.member[_e261_];
                                phi_428_ = _e265_;
                            } else {
                                phi_428_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e267_ = phi_428_;
                            let _e270_ = ((_e152_ * (_e146_ + 1u)) * 8u);
                            let _e273_ = uniforms.member.member_5_;
                            let _e275_ = select(_e273_, _e146_, (_e273_ == 0u));
                            let _e278_ = uniforms.member.member_4_;
                            let _e281_ = (_e278_ + (_e117_.x * _e275_));
                            if (_e281_ >= _e146_) {
                            } else {
                                let _e283_ = (_e281_ + _e275_);
                                let _e285_ = select(_e146_, _e283_, (_e283_ < _e146_));
                                let _e287_ = (_e270_ + (_e281_ * 8u));
                                let _e288_ = (_e287_ < _e126_);
                                if _e288_ {
                                    if _e288_ {
                                    } else {
                                        break;
                                    }
                                    let _e291_ = tile_checkpoints.member[_e287_];
                                    phi_469_ = _e291_;
                                } else {
                                    phi_469_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e293_ = phi_469_;
                                let _e294_ = (_e287_ + 1u);
                                let _e295_ = (_e294_ < _e126_);
                                if _e295_ {
                                    if _e295_ {
                                    } else {
                                        break;
                                    }
                                    let _e298_ = tile_checkpoints.member[_e294_];
                                    phi_482_ = _e298_;
                                } else {
                                    phi_482_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e300_ = phi_482_;
                                let _e301_ = (_e287_ + 2u);
                                let _e302_ = (_e301_ < _e126_);
                                if _e302_ {
                                    if _e302_ {
                                    } else {
                                        break;
                                    }
                                    let _e305_ = tile_checkpoints.member[_e301_];
                                    phi_495_ = _e305_;
                                } else {
                                    phi_495_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e307_ = phi_495_;
                                let _e308_ = (_e287_ + 3u);
                                let _e309_ = (_e308_ < _e126_);
                                if _e309_ {
                                    if _e309_ {
                                    } else {
                                        break;
                                    }
                                    let _e312_ = tile_checkpoints.member[_e308_];
                                    phi_508_ = _e312_;
                                } else {
                                    phi_508_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e314_ = phi_508_;
                                let _e315_ = (_e287_ + 4u);
                                let _e316_ = (_e315_ < _e126_);
                                if _e316_ {
                                    if _e316_ {
                                    } else {
                                        break;
                                    }
                                    let _e319_ = tile_checkpoints.member[_e315_];
                                    phi_521_ = _e319_;
                                } else {
                                    phi_521_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e321_ = phi_521_;
                                let _e322_ = (_e287_ + 5u);
                                let _e323_ = (_e322_ < _e126_);
                                if _e323_ {
                                    if _e323_ {
                                    } else {
                                        break;
                                    }
                                    let _e326_ = tile_checkpoints.member[_e322_];
                                    phi_534_ = _e326_;
                                } else {
                                    phi_534_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e328_ = phi_534_;
                                let _e329_ = (_e287_ + 6u);
                                let _e330_ = (_e329_ < _e126_);
                                if _e330_ {
                                    if _e330_ {
                                    } else {
                                        break;
                                    }
                                    let _e333_ = tile_checkpoints.member[_e329_];
                                    phi_547_ = _e333_;
                                } else {
                                    phi_547_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e335_ = phi_547_;
                                let _e336_ = (_e287_ + 7u);
                                let _e337_ = (_e336_ < _e126_);
                                if _e337_ {
                                    if _e337_ {
                                    } else {
                                        break;
                                    }
                                    let _e340_ = tile_checkpoints.member[_e336_];
                                    phi_560_ = _e340_;
                                } else {
                                    phi_560_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e342_ = phi_560_;
                                phi_9439_ = false;
                                phi_562_ = _e342_;
                                phi_565_ = _e335_;
                                phi_567_ = _e328_;
                                phi_569_ = _e321_;
                                phi_571_ = _e314_;
                                phi_573_ = _e307_;
                                phi_575_ = _e300_;
                                phi_577_ = _e293_;
                                phi_579_ = _e281_;
                                loop {
                                    let _e344_ = phi_9439_;
                                    let _e346_ = phi_562_;
                                    let _e348_ = phi_565_;
                                    let _e350_ = phi_567_;
                                    let _e352_ = phi_569_;
                                    let _e354_ = phi_571_;
                                    let _e356_ = phi_573_;
                                    let _e358_ = phi_575_;
                                    let _e360_ = phi_577_;
                                    let _e362_ = phi_579_;
                                    local_8_ = _e360_;
                                    local_9_ = _e360_;
                                    local_10_ = _e360_;
                                    local_11_ = _e360_;
                                    local_12_ = _e358_;
                                    local_13_ = _e358_;
                                    local_14_ = _e358_;
                                    local_15_ = _e358_;
                                    local_16_ = _e356_;
                                    local_17_ = _e356_;
                                    local_18_ = _e356_;
                                    local_19_ = _e356_;
                                    local_20_ = _e354_;
                                    local_21_ = _e354_;
                                    local_22_ = _e354_;
                                    local_23_ = _e354_;
                                    local_24_ = _e352_;
                                    local_25_ = _e352_;
                                    local_26_ = _e352_;
                                    local_27_ = _e352_;
                                    local_28_ = _e350_;
                                    local_29_ = _e350_;
                                    local_30_ = _e350_;
                                    local_31_ = _e350_;
                                    local_32_ = _e348_;
                                    local_33_ = _e348_;
                                    local_34_ = _e348_;
                                    local_35_ = _e348_;
                                    local_36_ = _e346_;
                                    local_37_ = _e346_;
                                    local_38_ = _e346_;
                                    local_39_ = _e346_;
                                    let _e363_ = (_e362_ < _e285_);
                                    if _e363_ {
                                        let _e364_ = (_e362_ * 256u);
                                        let _e365_ = (_e364_ + _e132_);
                                        let _e366_ = (_e365_ < _e143_);
                                        if (_e364_ >= _e143_) {
                                            phi_600_ = 0u;
                                        } else {
                                            let _e368_ = (_e143_ - _e364_);
                                            phi_600_ = select(_e368_, 256u, (_e368_ > 256u));
                                        }
                                        let _e372_ = phi_600_;
                                        if (_e362_ > _e281_) {
                                            if (_e132_ == 0u) {
                                                let _e376_ = (_e270_ + (_e362_ * 8u));
                                                let _e378_ = bitcast<u32>(_e360_.x);
                                                let _e379_ = (_e378_ & 2139095040u);
                                                if (_e379_ == 2139095040u) {
                                                    phi_622_ = true;
                                                } else {
                                                    phi_622_ = (_e379_ == 0u);
                                                }
                                                let _e383_ = phi_622_;
                                                let _e387_ = bitcast<u32>(_e360_.y);
                                                let _e388_ = (_e387_ & 2139095040u);
                                                if (_e388_ == 2139095040u) {
                                                    phi_639_ = true;
                                                } else {
                                                    phi_639_ = (_e388_ == 0u);
                                                }
                                                let _e392_ = phi_639_;
                                                let _e396_ = bitcast<u32>(_e360_.z);
                                                let _e397_ = (_e396_ & 2139095040u);
                                                if (_e397_ == 2139095040u) {
                                                    phi_656_ = true;
                                                } else {
                                                    phi_656_ = (_e397_ == 0u);
                                                }
                                                let _e401_ = phi_656_;
                                                let _e405_ = bitcast<u32>(_e360_.w);
                                                let _e406_ = (_e405_ & 2139095040u);
                                                if (_e406_ == 2139095040u) {
                                                    phi_673_ = true;
                                                } else {
                                                    phi_673_ = (_e406_ == 0u);
                                                }
                                                let _e410_ = phi_673_;
                                                let _e414_ = (_e376_ < _e126_);
                                                if _e414_ {
                                                    if _e414_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e376_] = vec4<f32>(bitcast<f32>(select(_e378_, 0u, _e383_)), bitcast<f32>(select(_e387_, 0u, _e392_)), bitcast<f32>(select(_e396_, 0u, _e401_)), bitcast<f32>(select(_e405_, 0u, _e410_)));
                                                }
                                                let _e417_ = (_e376_ + 1u);
                                                let _e419_ = bitcast<u32>(_e358_.x);
                                                let _e420_ = (_e419_ & 2139095040u);
                                                if (_e420_ == 2139095040u) {
                                                    phi_702_ = true;
                                                } else {
                                                    phi_702_ = (_e420_ == 0u);
                                                }
                                                let _e424_ = phi_702_;
                                                let _e428_ = bitcast<u32>(_e358_.y);
                                                let _e429_ = (_e428_ & 2139095040u);
                                                if (_e429_ == 2139095040u) {
                                                    phi_719_ = true;
                                                } else {
                                                    phi_719_ = (_e429_ == 0u);
                                                }
                                                let _e433_ = phi_719_;
                                                let _e437_ = bitcast<u32>(_e358_.z);
                                                let _e438_ = (_e437_ & 2139095040u);
                                                if (_e438_ == 2139095040u) {
                                                    phi_736_ = true;
                                                } else {
                                                    phi_736_ = (_e438_ == 0u);
                                                }
                                                let _e442_ = phi_736_;
                                                let _e446_ = bitcast<u32>(_e358_.w);
                                                let _e447_ = (_e446_ & 2139095040u);
                                                if (_e447_ == 2139095040u) {
                                                    phi_753_ = true;
                                                } else {
                                                    phi_753_ = (_e447_ == 0u);
                                                }
                                                let _e451_ = phi_753_;
                                                let _e455_ = (_e417_ < _e126_);
                                                if _e455_ {
                                                    if _e455_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e417_] = vec4<f32>(bitcast<f32>(select(_e419_, 0u, _e424_)), bitcast<f32>(select(_e428_, 0u, _e433_)), bitcast<f32>(select(_e437_, 0u, _e442_)), bitcast<f32>(select(_e446_, 0u, _e451_)));
                                                }
                                                let _e458_ = (_e376_ + 2u);
                                                let _e460_ = bitcast<u32>(_e356_.x);
                                                let _e461_ = (_e460_ & 2139095040u);
                                                if (_e461_ == 2139095040u) {
                                                    phi_782_ = true;
                                                } else {
                                                    phi_782_ = (_e461_ == 0u);
                                                }
                                                let _e465_ = phi_782_;
                                                let _e469_ = bitcast<u32>(_e356_.y);
                                                let _e470_ = (_e469_ & 2139095040u);
                                                if (_e470_ == 2139095040u) {
                                                    phi_799_ = true;
                                                } else {
                                                    phi_799_ = (_e470_ == 0u);
                                                }
                                                let _e474_ = phi_799_;
                                                let _e478_ = bitcast<u32>(_e356_.z);
                                                let _e479_ = (_e478_ & 2139095040u);
                                                if (_e479_ == 2139095040u) {
                                                    phi_816_ = true;
                                                } else {
                                                    phi_816_ = (_e479_ == 0u);
                                                }
                                                let _e483_ = phi_816_;
                                                let _e487_ = bitcast<u32>(_e356_.w);
                                                let _e488_ = (_e487_ & 2139095040u);
                                                if (_e488_ == 2139095040u) {
                                                    phi_833_ = true;
                                                } else {
                                                    phi_833_ = (_e488_ == 0u);
                                                }
                                                let _e492_ = phi_833_;
                                                let _e496_ = (_e458_ < _e126_);
                                                if _e496_ {
                                                    if _e496_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e458_] = vec4<f32>(bitcast<f32>(select(_e460_, 0u, _e465_)), bitcast<f32>(select(_e469_, 0u, _e474_)), bitcast<f32>(select(_e478_, 0u, _e483_)), bitcast<f32>(select(_e487_, 0u, _e492_)));
                                                }
                                                let _e499_ = (_e376_ + 3u);
                                                let _e501_ = bitcast<u32>(_e354_.x);
                                                let _e502_ = (_e501_ & 2139095040u);
                                                if (_e502_ == 2139095040u) {
                                                    phi_862_ = true;
                                                } else {
                                                    phi_862_ = (_e502_ == 0u);
                                                }
                                                let _e506_ = phi_862_;
                                                let _e510_ = bitcast<u32>(_e354_.y);
                                                let _e511_ = (_e510_ & 2139095040u);
                                                if (_e511_ == 2139095040u) {
                                                    phi_879_ = true;
                                                } else {
                                                    phi_879_ = (_e511_ == 0u);
                                                }
                                                let _e515_ = phi_879_;
                                                let _e519_ = bitcast<u32>(_e354_.z);
                                                let _e520_ = (_e519_ & 2139095040u);
                                                if (_e520_ == 2139095040u) {
                                                    phi_896_ = true;
                                                } else {
                                                    phi_896_ = (_e520_ == 0u);
                                                }
                                                let _e524_ = phi_896_;
                                                let _e528_ = bitcast<u32>(_e354_.w);
                                                let _e529_ = (_e528_ & 2139095040u);
                                                if (_e529_ == 2139095040u) {
                                                    phi_913_ = true;
                                                } else {
                                                    phi_913_ = (_e529_ == 0u);
                                                }
                                                let _e533_ = phi_913_;
                                                let _e537_ = (_e499_ < _e126_);
                                                if _e537_ {
                                                    if _e537_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e499_] = vec4<f32>(bitcast<f32>(select(_e501_, 0u, _e506_)), bitcast<f32>(select(_e510_, 0u, _e515_)), bitcast<f32>(select(_e519_, 0u, _e524_)), bitcast<f32>(select(_e528_, 0u, _e533_)));
                                                }
                                                let _e540_ = (_e376_ + 4u);
                                                let _e542_ = bitcast<u32>(_e352_.x);
                                                let _e543_ = (_e542_ & 2139095040u);
                                                if (_e543_ == 2139095040u) {
                                                    phi_942_ = true;
                                                } else {
                                                    phi_942_ = (_e543_ == 0u);
                                                }
                                                let _e547_ = phi_942_;
                                                let _e551_ = bitcast<u32>(_e352_.y);
                                                let _e552_ = (_e551_ & 2139095040u);
                                                if (_e552_ == 2139095040u) {
                                                    phi_959_ = true;
                                                } else {
                                                    phi_959_ = (_e552_ == 0u);
                                                }
                                                let _e556_ = phi_959_;
                                                let _e560_ = bitcast<u32>(_e352_.z);
                                                let _e561_ = (_e560_ & 2139095040u);
                                                if (_e561_ == 2139095040u) {
                                                    phi_976_ = true;
                                                } else {
                                                    phi_976_ = (_e561_ == 0u);
                                                }
                                                let _e565_ = phi_976_;
                                                let _e569_ = bitcast<u32>(_e352_.w);
                                                let _e570_ = (_e569_ & 2139095040u);
                                                if (_e570_ == 2139095040u) {
                                                    phi_993_ = true;
                                                } else {
                                                    phi_993_ = (_e570_ == 0u);
                                                }
                                                let _e574_ = phi_993_;
                                                let _e578_ = (_e540_ < _e126_);
                                                if _e578_ {
                                                    if _e578_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e540_] = vec4<f32>(bitcast<f32>(select(_e542_, 0u, _e547_)), bitcast<f32>(select(_e551_, 0u, _e556_)), bitcast<f32>(select(_e560_, 0u, _e565_)), bitcast<f32>(select(_e569_, 0u, _e574_)));
                                                }
                                                let _e581_ = (_e376_ + 5u);
                                                let _e583_ = bitcast<u32>(_e350_.x);
                                                let _e584_ = (_e583_ & 2139095040u);
                                                if (_e584_ == 2139095040u) {
                                                    phi_1022_ = true;
                                                } else {
                                                    phi_1022_ = (_e584_ == 0u);
                                                }
                                                let _e588_ = phi_1022_;
                                                let _e592_ = bitcast<u32>(_e350_.y);
                                                let _e593_ = (_e592_ & 2139095040u);
                                                if (_e593_ == 2139095040u) {
                                                    phi_1039_ = true;
                                                } else {
                                                    phi_1039_ = (_e593_ == 0u);
                                                }
                                                let _e597_ = phi_1039_;
                                                let _e601_ = bitcast<u32>(_e350_.z);
                                                let _e602_ = (_e601_ & 2139095040u);
                                                if (_e602_ == 2139095040u) {
                                                    phi_1056_ = true;
                                                } else {
                                                    phi_1056_ = (_e602_ == 0u);
                                                }
                                                let _e606_ = phi_1056_;
                                                let _e610_ = bitcast<u32>(_e350_.w);
                                                let _e611_ = (_e610_ & 2139095040u);
                                                if (_e611_ == 2139095040u) {
                                                    phi_1073_ = true;
                                                } else {
                                                    phi_1073_ = (_e611_ == 0u);
                                                }
                                                let _e615_ = phi_1073_;
                                                let _e619_ = (_e581_ < _e126_);
                                                if _e619_ {
                                                    if _e619_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e581_] = vec4<f32>(bitcast<f32>(select(_e583_, 0u, _e588_)), bitcast<f32>(select(_e592_, 0u, _e597_)), bitcast<f32>(select(_e601_, 0u, _e606_)), bitcast<f32>(select(_e610_, 0u, _e615_)));
                                                }
                                                let _e622_ = (_e376_ + 6u);
                                                let _e624_ = bitcast<u32>(_e348_.x);
                                                let _e625_ = (_e624_ & 2139095040u);
                                                if (_e625_ == 2139095040u) {
                                                    phi_1102_ = true;
                                                } else {
                                                    phi_1102_ = (_e625_ == 0u);
                                                }
                                                let _e629_ = phi_1102_;
                                                let _e633_ = bitcast<u32>(_e348_.y);
                                                let _e634_ = (_e633_ & 2139095040u);
                                                if (_e634_ == 2139095040u) {
                                                    phi_1119_ = true;
                                                } else {
                                                    phi_1119_ = (_e634_ == 0u);
                                                }
                                                let _e638_ = phi_1119_;
                                                let _e642_ = bitcast<u32>(_e348_.z);
                                                let _e643_ = (_e642_ & 2139095040u);
                                                if (_e643_ == 2139095040u) {
                                                    phi_1136_ = true;
                                                } else {
                                                    phi_1136_ = (_e643_ == 0u);
                                                }
                                                let _e647_ = phi_1136_;
                                                let _e651_ = bitcast<u32>(_e348_.w);
                                                let _e652_ = (_e651_ & 2139095040u);
                                                if (_e652_ == 2139095040u) {
                                                    phi_1153_ = true;
                                                } else {
                                                    phi_1153_ = (_e652_ == 0u);
                                                }
                                                let _e656_ = phi_1153_;
                                                let _e660_ = (_e622_ < _e126_);
                                                if _e660_ {
                                                    if _e660_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e622_] = vec4<f32>(bitcast<f32>(select(_e624_, 0u, _e629_)), bitcast<f32>(select(_e633_, 0u, _e638_)), bitcast<f32>(select(_e642_, 0u, _e647_)), bitcast<f32>(select(_e651_, 0u, _e656_)));
                                                }
                                                let _e663_ = (_e376_ + 7u);
                                                let _e665_ = bitcast<u32>(_e346_.x);
                                                let _e666_ = (_e665_ & 2139095040u);
                                                if (_e666_ == 2139095040u) {
                                                    phi_1182_ = true;
                                                } else {
                                                    phi_1182_ = (_e666_ == 0u);
                                                }
                                                let _e670_ = phi_1182_;
                                                let _e674_ = bitcast<u32>(_e346_.y);
                                                let _e675_ = (_e674_ & 2139095040u);
                                                if (_e675_ == 2139095040u) {
                                                    phi_1199_ = true;
                                                } else {
                                                    phi_1199_ = (_e675_ == 0u);
                                                }
                                                let _e679_ = phi_1199_;
                                                let _e683_ = bitcast<u32>(_e346_.z);
                                                let _e684_ = (_e683_ & 2139095040u);
                                                if (_e684_ == 2139095040u) {
                                                    phi_1216_ = true;
                                                } else {
                                                    phi_1216_ = (_e684_ == 0u);
                                                }
                                                let _e688_ = phi_1216_;
                                                let _e692_ = bitcast<u32>(_e346_.w);
                                                let _e693_ = (_e692_ & 2139095040u);
                                                if (_e693_ == 2139095040u) {
                                                    phi_1233_ = true;
                                                } else {
                                                    phi_1233_ = (_e693_ == 0u);
                                                }
                                                let _e697_ = phi_1233_;
                                                let _e701_ = (_e663_ < _e126_);
                                                if _e701_ {
                                                    if _e701_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e663_] = vec4<f32>(bitcast<f32>(select(_e665_, 0u, _e670_)), bitcast<f32>(select(_e674_, 0u, _e679_)), bitcast<f32>(select(_e683_, 0u, _e688_)), bitcast<f32>(select(_e692_, 0u, _e697_)));
                                                }
                                            }
                                        }
                                        workgroupBarrier();
                                        let _e706_ = (((_e152_ * _e143_) + _e365_) * select(2u, 1u, _e157_));
                                        if _e366_ {
                                            let _e707_ = (_e706_ < _e120_);
                                            if _e707_ {
                                                if _e707_ {
                                                } else {
                                                    phi_10197_ = true;
                                                    break;
                                                }
                                                let _e710_ = inputs.member[_e706_];
                                                phi_1267_ = _e710_;
                                            } else {
                                                phi_1267_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e712_ = phi_1267_;
                                            phi_1268_ = _e712_;
                                        } else {
                                            phi_1268_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e714_ = phi_1268_;
                                        if _e366_ {
                                            if _e157_ {
                                                phi_1288_ = vec4<f32>();
                                            } else {
                                                let _e715_ = (_e706_ + 1u);
                                                let _e716_ = (_e715_ < _e120_);
                                                if _e716_ {
                                                    if _e716_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    let _e719_ = inputs.member[_e715_];
                                                    phi_1287_ = _e719_;
                                                } else {
                                                    phi_1287_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e721_ = phi_1287_;
                                                phi_1288_ = _e721_;
                                            }
                                            let _e723_ = phi_1288_;
                                            phi_1289_ = _e723_;
                                        } else {
                                            phi_1289_ = vec4<f32>();
                                        }
                                        let _e725_ = phi_1289_;
                                        let _e726_ = select(true, _e157_, _e366_);
                                        let _e728_ = select(_e725_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e726_));
                                        if _e366_ {
                                            if _e161_ {
                                                let _e729_ = (_e706_ < _e122_);
                                                if _e729_ {
                                                    if _e729_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    let _e732_ = p_carrier.member[_e706_];
                                                    phi_1312_ = _e732_;
                                                } else {
                                                    phi_1312_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e734_ = phi_1312_;
                                                phi_1313_ = _e734_;
                                            } else {
                                                phi_1313_ = vec4<f32>();
                                            }
                                            let _e736_ = phi_1313_;
                                            phi_1315_ = _e736_;
                                            phi_1316_ = select(true, false, _e161_);
                                        } else {
                                            phi_1315_ = vec4<f32>();
                                            phi_1316_ = true;
                                        }
                                        let _e739_ = phi_1315_;
                                        let _e741_ = phi_1316_;
                                        let _e743_ = select(_e739_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e741_));
                                        if _e366_ {
                                            if _e161_ {
                                                if _e157_ {
                                                    phi_1343_ = vec4<f32>();
                                                } else {
                                                    let _e744_ = (_e706_ + 1u);
                                                    let _e745_ = (_e744_ < _e122_);
                                                    if _e745_ {
                                                        if _e745_ {
                                                        } else {
                                                            phi_10197_ = true;
                                                            break;
                                                        }
                                                        let _e748_ = p_carrier.member[_e744_];
                                                        phi_1342_ = _e748_;
                                                    } else {
                                                        phi_1342_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e750_ = phi_1342_;
                                                    phi_1343_ = _e750_;
                                                }
                                                let _e752_ = phi_1343_;
                                                phi_1344_ = _e752_;
                                            } else {
                                                phi_1344_ = vec4<f32>();
                                            }
                                            let _e754_ = phi_1344_;
                                            phi_1346_ = _e754_;
                                            phi_1347_ = select(true, _e157_, _e161_);
                                        } else {
                                            phi_1346_ = vec4<f32>();
                                            phi_1347_ = true;
                                        }
                                        let _e757_ = phi_1346_;
                                        let _e759_ = phi_1347_;
                                        let _e761_ = select(_e757_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e759_));
                                        phi_9350_ = _e344_;
                                        phi_1353_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1356_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1358_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1360_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1362_ = _e346_;
                                        phi_1364_ = _e348_;
                                        phi_1366_ = _e350_;
                                        phi_1368_ = _e352_;
                                        phi_1370_ = _e354_;
                                        phi_1372_ = _e356_;
                                        phi_1374_ = _e358_;
                                        phi_1376_ = _e360_;
                                        phi_1378_ = 0u;
                                        loop {
                                            let _e763_ = phi_9350_;
                                            let _e765_ = phi_1353_;
                                            let _e767_ = phi_1356_;
                                            let _e769_ = phi_1358_;
                                            let _e771_ = phi_1360_;
                                            let _e773_ = phi_1362_;
                                            let _e775_ = phi_1364_;
                                            let _e777_ = phi_1366_;
                                            let _e779_ = phi_1368_;
                                            let _e781_ = phi_1370_;
                                            let _e783_ = phi_1372_;
                                            let _e785_ = phi_1374_;
                                            let _e787_ = phi_1376_;
                                            let _e789_ = phi_1378_;
                                            local_4_ = _e771_;
                                            local_5_ = _e767_;
                                            local_6_ = _e769_;
                                            local_7_ = _e765_;
                                            local_40_ = _e773_;
                                            local_41_ = _e775_;
                                            local_42_ = _e777_;
                                            local_43_ = _e779_;
                                            local_44_ = _e781_;
                                            local_45_ = _e783_;
                                            local_46_ = _e785_;
                                            local_47_ = _e787_;
                                            let _e790_ = (_e789_ < 4u);
                                            if _e790_ {
                                                let _e791_ = (_e789_ & 3u);
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_1396_ = _e169_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1396_ = _e169_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1396_ = _e169_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1396_ = _e169_.w;
                                                        break;
                                                    }
                                                }
                                                let _e798_ = phi_1396_;
                                                let _e799_ = bitcast<u32>(_e798_);
                                                let _e800_ = (_e799_ & 2139095040u);
                                                let _e801_ = (_e800_ == 2139095040u);
                                                if _e801_ {
                                                    if ((_e799_ & 2147483647u) > 2139095040u) {
                                                        phi_1462_ = 0f;
                                                    } else {
                                                        if ((_e799_ & 2147483648u) == 0u) {
                                                            phi_1461_ = 0.999995f;
                                                        } else {
                                                            phi_1461_ = 0f;
                                                        }
                                                        let _e818_ = phi_1461_;
                                                        phi_1462_ = _e818_;
                                                    }
                                                    let _e820_ = phi_1462_;
                                                    phi_1521_ = _e820_;
                                                } else {
                                                    if (_e798_ < 0f) {
                                                        phi_1520_ = 0f;
                                                    } else {
                                                        if (_e798_ > 0.999995f) {
                                                            phi_1519_ = 0.999995f;
                                                        } else {
                                                            if _e801_ {
                                                                phi_1513_ = true;
                                                            } else {
                                                                phi_1513_ = (_e800_ == 0u);
                                                            }
                                                            let _e806_ = phi_1513_;
                                                            phi_1519_ = bitcast<f32>(select(_e799_, 0u, _e806_));
                                                        }
                                                        let _e810_ = phi_1519_;
                                                        phi_1520_ = _e810_;
                                                    }
                                                    let _e812_ = phi_1520_;
                                                    phi_1521_ = _e812_;
                                                }
                                                let _e822_ = phi_1521_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_1532_ = _e176_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1532_ = _e176_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1532_ = _e176_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1532_ = _e176_.w;
                                                        break;
                                                    }
                                                }
                                                let _e829_ = phi_1532_;
                                                let _e830_ = bitcast<u32>(_e829_);
                                                let _e831_ = (_e830_ & 2139095040u);
                                                let _e832_ = (_e831_ == 2139095040u);
                                                if _e832_ {
                                                    if ((_e830_ & 2147483647u) > 2139095040u) {
                                                        phi_1599_ = 0f;
                                                    } else {
                                                        if ((_e830_ & 2147483648u) == 0u) {
                                                            phi_1598_ = 4f;
                                                        } else {
                                                            phi_1598_ = -4f;
                                                        }
                                                        let _e849_ = phi_1598_;
                                                        phi_1599_ = _e849_;
                                                    }
                                                    let _e851_ = phi_1599_;
                                                    phi_1658_ = _e851_;
                                                } else {
                                                    if (_e829_ < -4f) {
                                                        phi_1657_ = -4f;
                                                    } else {
                                                        if (_e829_ > 4f) {
                                                            phi_1656_ = 4f;
                                                        } else {
                                                            if _e832_ {
                                                                phi_1650_ = true;
                                                            } else {
                                                                phi_1650_ = (_e831_ == 0u);
                                                            }
                                                            let _e837_ = phi_1650_;
                                                            phi_1656_ = bitcast<f32>(select(_e830_, 0u, _e837_));
                                                        }
                                                        let _e841_ = phi_1656_;
                                                        phi_1657_ = _e841_;
                                                    }
                                                    let _e843_ = phi_1657_;
                                                    phi_1658_ = _e843_;
                                                }
                                                let _e853_ = phi_1658_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_1669_ = _e183_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1669_ = _e183_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1669_ = _e183_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1669_ = _e183_.w;
                                                        break;
                                                    }
                                                }
                                                let _e860_ = phi_1669_;
                                                let _e861_ = bitcast<u32>(_e860_);
                                                let _e862_ = (_e861_ & 2139095040u);
                                                let _e863_ = (_e862_ == 2139095040u);
                                                if _e863_ {
                                                    if ((_e861_ & 2147483647u) > 2139095040u) {
                                                        phi_1735_ = 0f;
                                                    } else {
                                                        if ((_e861_ & 2147483648u) == 0u) {
                                                            phi_1734_ = 4f;
                                                        } else {
                                                            phi_1734_ = 0f;
                                                        }
                                                        let _e880_ = phi_1734_;
                                                        phi_1735_ = _e880_;
                                                    }
                                                    let _e882_ = phi_1735_;
                                                    phi_1794_ = _e882_;
                                                } else {
                                                    if (_e860_ < 0f) {
                                                        phi_1793_ = 0f;
                                                    } else {
                                                        if (_e860_ > 4f) {
                                                            phi_1792_ = 4f;
                                                        } else {
                                                            if _e863_ {
                                                                phi_1786_ = true;
                                                            } else {
                                                                phi_1786_ = (_e862_ == 0u);
                                                            }
                                                            let _e868_ = phi_1786_;
                                                            phi_1792_ = bitcast<f32>(select(_e861_, 0u, _e868_));
                                                        }
                                                        let _e872_ = phi_1792_;
                                                        phi_1793_ = _e872_;
                                                    }
                                                    let _e874_ = phi_1793_;
                                                    phi_1794_ = _e874_;
                                                }
                                                let _e884_ = phi_1794_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_1805_ = _e190_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1805_ = _e190_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1805_ = _e190_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1805_ = _e190_.w;
                                                        break;
                                                    }
                                                }
                                                let _e891_ = phi_1805_;
                                                let _e892_ = bitcast<u32>(_e891_);
                                                let _e893_ = (_e892_ & 2139095040u);
                                                let _e894_ = (_e893_ == 2139095040u);
                                                if _e894_ {
                                                    if ((_e892_ & 2147483647u) > 2139095040u) {
                                                        phi_1871_ = 0f;
                                                    } else {
                                                        if ((_e892_ & 2147483648u) == 0u) {
                                                            phi_1870_ = 1f;
                                                        } else {
                                                            phi_1870_ = 0f;
                                                        }
                                                        let _e911_ = phi_1870_;
                                                        phi_1871_ = _e911_;
                                                    }
                                                    let _e913_ = phi_1871_;
                                                    phi_1930_ = _e913_;
                                                } else {
                                                    if (_e891_ < 0f) {
                                                        phi_1929_ = 0f;
                                                    } else {
                                                        if (_e891_ > 1f) {
                                                            phi_1928_ = 1f;
                                                        } else {
                                                            if _e894_ {
                                                                phi_1922_ = true;
                                                            } else {
                                                                phi_1922_ = (_e893_ == 0u);
                                                            }
                                                            let _e899_ = phi_1922_;
                                                            phi_1928_ = bitcast<f32>(select(_e892_, 0u, _e899_));
                                                        }
                                                        let _e903_ = phi_1928_;
                                                        phi_1929_ = _e903_;
                                                    }
                                                    let _e905_ = phi_1929_;
                                                    phi_1930_ = _e905_;
                                                }
                                                let _e915_ = phi_1930_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_1941_ = _e197_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1941_ = _e197_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1941_ = _e197_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1941_ = _e197_.w;
                                                        break;
                                                    }
                                                }
                                                let _e922_ = phi_1941_;
                                                let _e923_ = bitcast<u32>(_e922_);
                                                let _e924_ = (_e923_ & 2139095040u);
                                                let _e925_ = (_e924_ == 2139095040u);
                                                if _e925_ {
                                                    if ((_e923_ & 2147483647u) > 2139095040u) {
                                                        phi_2007_ = 0f;
                                                    } else {
                                                        if ((_e923_ & 2147483648u) == 0u) {
                                                            phi_2006_ = 1000000000f;
                                                        } else {
                                                            phi_2006_ = 0f;
                                                        }
                                                        let _e942_ = phi_2006_;
                                                        phi_2007_ = _e942_;
                                                    }
                                                    let _e944_ = phi_2007_;
                                                    phi_2066_ = _e944_;
                                                } else {
                                                    if (_e922_ < 0f) {
                                                        phi_2065_ = 0f;
                                                    } else {
                                                        if (_e922_ > 1000000000f) {
                                                            phi_2064_ = 1000000000f;
                                                        } else {
                                                            if _e925_ {
                                                                phi_2058_ = true;
                                                            } else {
                                                                phi_2058_ = (_e924_ == 0u);
                                                            }
                                                            let _e930_ = phi_2058_;
                                                            phi_2064_ = bitcast<f32>(select(_e923_, 0u, _e930_));
                                                        }
                                                        let _e934_ = phi_2064_;
                                                        phi_2065_ = _e934_;
                                                    }
                                                    let _e936_ = phi_2065_;
                                                    phi_2066_ = _e936_;
                                                }
                                                let _e946_ = phi_2066_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2077_ = _e204_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2077_ = _e204_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2077_ = _e204_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2077_ = _e204_.w;
                                                        break;
                                                    }
                                                }
                                                let _e953_ = phi_2077_;
                                                let _e954_ = bitcast<u32>(_e953_);
                                                let _e955_ = (_e954_ & 2139095040u);
                                                let _e956_ = (_e955_ == 2139095040u);
                                                if _e956_ {
                                                    if ((_e954_ & 2147483647u) > 2139095040u) {
                                                        phi_2143_ = 1f;
                                                    } else {
                                                        if ((_e954_ & 2147483648u) == 0u) {
                                                            phi_2142_ = 1000000f;
                                                        } else {
                                                            phi_2142_ = 0.000000000001f;
                                                        }
                                                        let _e973_ = phi_2142_;
                                                        phi_2143_ = _e973_;
                                                    }
                                                    let _e975_ = phi_2143_;
                                                    phi_2202_ = _e975_;
                                                } else {
                                                    if (_e953_ < 0.000000000001f) {
                                                        phi_2201_ = 0.000000000001f;
                                                    } else {
                                                        if (_e953_ > 1000000f) {
                                                            phi_2200_ = 1000000f;
                                                        } else {
                                                            if _e956_ {
                                                                phi_2194_ = true;
                                                            } else {
                                                                phi_2194_ = (_e955_ == 0u);
                                                            }
                                                            let _e961_ = phi_2194_;
                                                            phi_2200_ = bitcast<f32>(select(_e954_, 0u, _e961_));
                                                        }
                                                        let _e965_ = phi_2200_;
                                                        phi_2201_ = _e965_;
                                                    }
                                                    let _e967_ = phi_2201_;
                                                    phi_2202_ = _e967_;
                                                }
                                                let _e977_ = phi_2202_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2213_ = _e211_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2213_ = _e211_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2213_ = _e211_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2213_ = _e211_.w;
                                                        break;
                                                    }
                                                }
                                                let _e984_ = phi_2213_;
                                                let _e985_ = bitcast<u32>(_e984_);
                                                let _e986_ = (_e985_ & 2139095040u);
                                                let _e987_ = (_e986_ == 2139095040u);
                                                if _e987_ {
                                                    if ((_e985_ & 2147483647u) > 2139095040u) {
                                                        phi_2279_ = 0f;
                                                    } else {
                                                        if ((_e985_ & 2147483648u) == 0u) {
                                                            phi_2278_ = 40f;
                                                        } else {
                                                            phi_2278_ = -40f;
                                                        }
                                                        let _e1004_ = phi_2278_;
                                                        phi_2279_ = _e1004_;
                                                    }
                                                    let _e1006_ = phi_2279_;
                                                    phi_2338_ = _e1006_;
                                                } else {
                                                    if (_e984_ < -40f) {
                                                        phi_2337_ = -40f;
                                                    } else {
                                                        if (_e984_ > 40f) {
                                                            phi_2336_ = 40f;
                                                        } else {
                                                            if _e987_ {
                                                                phi_2330_ = true;
                                                            } else {
                                                                phi_2330_ = (_e986_ == 0u);
                                                            }
                                                            let _e992_ = phi_2330_;
                                                            phi_2336_ = bitcast<f32>(select(_e985_, 0u, _e992_));
                                                        }
                                                        let _e996_ = phi_2336_;
                                                        phi_2337_ = _e996_;
                                                    }
                                                    let _e998_ = phi_2337_;
                                                    phi_2338_ = _e998_;
                                                }
                                                let _e1008_ = phi_2338_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2349_ = _e218_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2349_ = _e218_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2349_ = _e218_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2349_ = _e218_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1015_ = phi_2349_;
                                                let _e1016_ = bitcast<u32>(_e1015_);
                                                let _e1017_ = (_e1016_ & 2139095040u);
                                                let _e1018_ = (_e1017_ == 2139095040u);
                                                if _e1018_ {
                                                    if ((_e1016_ & 2147483647u) > 2139095040u) {
                                                        phi_2415_ = 0f;
                                                    } else {
                                                        if ((_e1016_ & 2147483648u) == 0u) {
                                                            phi_2414_ = 32f;
                                                        } else {
                                                            phi_2414_ = -32f;
                                                        }
                                                        let _e1035_ = phi_2414_;
                                                        phi_2415_ = _e1035_;
                                                    }
                                                    let _e1037_ = phi_2415_;
                                                    phi_2474_ = _e1037_;
                                                } else {
                                                    if (_e1015_ < -32f) {
                                                        phi_2473_ = -32f;
                                                    } else {
                                                        if (_e1015_ > 32f) {
                                                            phi_2472_ = 32f;
                                                        } else {
                                                            if _e1018_ {
                                                                phi_2466_ = true;
                                                            } else {
                                                                phi_2466_ = (_e1017_ == 0u);
                                                            }
                                                            let _e1023_ = phi_2466_;
                                                            phi_2472_ = bitcast<f32>(select(_e1016_, 0u, _e1023_));
                                                        }
                                                        let _e1027_ = phi_2472_;
                                                        phi_2473_ = _e1027_;
                                                    }
                                                    let _e1029_ = phi_2473_;
                                                    phi_2474_ = _e1029_;
                                                }
                                                let _e1039_ = phi_2474_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2485_ = _e225_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2485_ = _e225_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2485_ = _e225_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2485_ = _e225_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1046_ = phi_2485_;
                                                let _e1047_ = bitcast<u32>(_e1046_);
                                                let _e1048_ = (_e1047_ & 2139095040u);
                                                let _e1049_ = (_e1048_ == 2139095040u);
                                                if _e1049_ {
                                                    if ((_e1047_ & 2147483647u) > 2139095040u) {
                                                        phi_2551_ = 0f;
                                                    } else {
                                                        if ((_e1047_ & 2147483648u) == 0u) {
                                                            phi_2550_ = 4f;
                                                        } else {
                                                            phi_2550_ = -5f;
                                                        }
                                                        let _e1066_ = phi_2550_;
                                                        phi_2551_ = _e1066_;
                                                    }
                                                    let _e1068_ = phi_2551_;
                                                    phi_2610_ = _e1068_;
                                                } else {
                                                    if (_e1046_ < -5f) {
                                                        phi_2609_ = -5f;
                                                    } else {
                                                        if (_e1046_ > 4f) {
                                                            phi_2608_ = 4f;
                                                        } else {
                                                            if _e1049_ {
                                                                phi_2602_ = true;
                                                            } else {
                                                                phi_2602_ = (_e1048_ == 0u);
                                                            }
                                                            let _e1054_ = phi_2602_;
                                                            phi_2608_ = bitcast<f32>(select(_e1047_, 0u, _e1054_));
                                                        }
                                                        let _e1058_ = phi_2608_;
                                                        phi_2609_ = _e1058_;
                                                    }
                                                    let _e1060_ = phi_2609_;
                                                    phi_2610_ = _e1060_;
                                                }
                                                let _e1070_ = phi_2610_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2621_ = _e232_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2621_ = _e232_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2621_ = _e232_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2621_ = _e232_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1077_ = phi_2621_;
                                                let _e1078_ = bitcast<u32>(_e1077_);
                                                let _e1079_ = (_e1078_ & 2139095040u);
                                                let _e1080_ = (_e1079_ == 2139095040u);
                                                if _e1080_ {
                                                    if ((_e1078_ & 2147483647u) > 2139095040u) {
                                                        phi_2688_ = 0f;
                                                    } else {
                                                        if ((_e1078_ & 2147483648u) == 0u) {
                                                            phi_2687_ = 4f;
                                                        } else {
                                                            phi_2687_ = -4f;
                                                        }
                                                        let _e1097_ = phi_2687_;
                                                        phi_2688_ = _e1097_;
                                                    }
                                                    let _e1099_ = phi_2688_;
                                                    phi_2747_ = _e1099_;
                                                } else {
                                                    if (_e1077_ < -4f) {
                                                        phi_2746_ = -4f;
                                                    } else {
                                                        if (_e1077_ > 4f) {
                                                            phi_2745_ = 4f;
                                                        } else {
                                                            if _e1080_ {
                                                                phi_2739_ = true;
                                                            } else {
                                                                phi_2739_ = (_e1079_ == 0u);
                                                            }
                                                            let _e1085_ = phi_2739_;
                                                            phi_2745_ = bitcast<f32>(select(_e1078_, 0u, _e1085_));
                                                        }
                                                        let _e1089_ = phi_2745_;
                                                        phi_2746_ = _e1089_;
                                                    }
                                                    let _e1091_ = phi_2746_;
                                                    phi_2747_ = _e1091_;
                                                }
                                                let _e1101_ = phi_2747_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2758_ = _e239_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2758_ = _e239_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2758_ = _e239_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2758_ = _e239_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1108_ = phi_2758_;
                                                let _e1109_ = bitcast<u32>(_e1108_);
                                                let _e1110_ = (_e1109_ & 2139095040u);
                                                let _e1111_ = (_e1110_ == 2139095040u);
                                                if _e1111_ {
                                                    if ((_e1109_ & 2147483647u) > 2139095040u) {
                                                        phi_2825_ = 0f;
                                                    } else {
                                                        if ((_e1109_ & 2147483648u) == 0u) {
                                                            phi_2824_ = 16f;
                                                        } else {
                                                            phi_2824_ = -16f;
                                                        }
                                                        let _e1128_ = phi_2824_;
                                                        phi_2825_ = _e1128_;
                                                    }
                                                    let _e1130_ = phi_2825_;
                                                    phi_2884_ = _e1130_;
                                                } else {
                                                    if (_e1108_ < -16f) {
                                                        phi_2883_ = -16f;
                                                    } else {
                                                        if (_e1108_ > 16f) {
                                                            phi_2882_ = 16f;
                                                        } else {
                                                            if _e1111_ {
                                                                phi_2876_ = true;
                                                            } else {
                                                                phi_2876_ = (_e1110_ == 0u);
                                                            }
                                                            let _e1116_ = phi_2876_;
                                                            phi_2882_ = bitcast<f32>(select(_e1109_, 0u, _e1116_));
                                                        }
                                                        let _e1120_ = phi_2882_;
                                                        phi_2883_ = _e1120_;
                                                    }
                                                    let _e1122_ = phi_2883_;
                                                    phi_2884_ = _e1122_;
                                                }
                                                let _e1132_ = phi_2884_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_2895_ = _e246_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2895_ = _e246_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2895_ = _e246_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2895_ = _e246_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1139_ = phi_2895_;
                                                let _e1140_ = bitcast<u32>(_e1139_);
                                                let _e1141_ = (_e1140_ & 2139095040u);
                                                let _e1142_ = (_e1141_ == 2139095040u);
                                                if _e1142_ {
                                                    if ((_e1140_ & 2147483647u) > 2139095040u) {
                                                        phi_2961_ = 0f;
                                                    } else {
                                                        if ((_e1140_ & 2147483648u) == 0u) {
                                                            phi_2960_ = 32f;
                                                        } else {
                                                            phi_2960_ = 0f;
                                                        }
                                                        let _e1159_ = phi_2960_;
                                                        phi_2961_ = _e1159_;
                                                    }
                                                    let _e1161_ = phi_2961_;
                                                    phi_3020_ = _e1161_;
                                                } else {
                                                    if (_e1139_ < 0f) {
                                                        phi_3019_ = 0f;
                                                    } else {
                                                        if (_e1139_ > 32f) {
                                                            phi_3018_ = 32f;
                                                        } else {
                                                            if _e1142_ {
                                                                phi_3012_ = true;
                                                            } else {
                                                                phi_3012_ = (_e1141_ == 0u);
                                                            }
                                                            let _e1147_ = phi_3012_;
                                                            phi_3018_ = bitcast<f32>(select(_e1140_, 0u, _e1147_));
                                                        }
                                                        let _e1151_ = phi_3018_;
                                                        phi_3019_ = _e1151_;
                                                    }
                                                    let _e1153_ = phi_3019_;
                                                    phi_3020_ = _e1153_;
                                                }
                                                let _e1163_ = phi_3020_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3031_ = _e253_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3031_ = _e253_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3031_ = _e253_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3031_ = _e253_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1170_ = phi_3031_;
                                                let _e1171_ = bitcast<u32>(_e1170_);
                                                let _e1172_ = (_e1171_ & 2139095040u);
                                                let _e1173_ = (_e1172_ == 2139095040u);
                                                if _e1173_ {
                                                    if ((_e1171_ & 2147483647u) > 2139095040u) {
                                                        phi_3098_ = 0f;
                                                    } else {
                                                        if ((_e1171_ & 2147483648u) == 0u) {
                                                            phi_3097_ = 1f;
                                                        } else {
                                                            phi_3097_ = -1f;
                                                        }
                                                        let _e1190_ = phi_3097_;
                                                        phi_3098_ = _e1190_;
                                                    }
                                                    let _e1192_ = phi_3098_;
                                                    phi_3157_ = _e1192_;
                                                } else {
                                                    if (_e1170_ < -1f) {
                                                        phi_3156_ = -1f;
                                                    } else {
                                                        if (_e1170_ > 1f) {
                                                            phi_3155_ = 1f;
                                                        } else {
                                                            if _e1173_ {
                                                                phi_3149_ = true;
                                                            } else {
                                                                phi_3149_ = (_e1172_ == 0u);
                                                            }
                                                            let _e1178_ = phi_3149_;
                                                            phi_3155_ = bitcast<f32>(select(_e1171_, 0u, _e1178_));
                                                        }
                                                        let _e1182_ = phi_3155_;
                                                        phi_3156_ = _e1182_;
                                                    }
                                                    let _e1184_ = phi_3156_;
                                                    phi_3157_ = _e1184_;
                                                }
                                                let _e1194_ = phi_3157_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3168_ = _e260_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3168_ = _e260_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3168_ = _e260_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3168_ = _e260_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1201_ = phi_3168_;
                                                let _e1202_ = bitcast<u32>(_e1201_);
                                                let _e1203_ = (_e1202_ & 2139095040u);
                                                let _e1204_ = (_e1203_ == 2139095040u);
                                                if _e1204_ {
                                                    if ((_e1202_ & 2147483647u) > 2139095040u) {
                                                        phi_3234_ = 0f;
                                                    } else {
                                                        if ((_e1202_ & 2147483648u) == 0u) {
                                                            phi_3233_ = 1f;
                                                        } else {
                                                            phi_3233_ = 0f;
                                                        }
                                                        let _e1221_ = phi_3233_;
                                                        phi_3234_ = _e1221_;
                                                    }
                                                    let _e1223_ = phi_3234_;
                                                    phi_3293_ = _e1223_;
                                                } else {
                                                    if (_e1201_ < 0f) {
                                                        phi_3292_ = 0f;
                                                    } else {
                                                        if (_e1201_ > 1f) {
                                                            phi_3291_ = 1f;
                                                        } else {
                                                            if _e1204_ {
                                                                phi_3285_ = true;
                                                            } else {
                                                                phi_3285_ = (_e1203_ == 0u);
                                                            }
                                                            let _e1209_ = phi_3285_;
                                                            phi_3291_ = bitcast<f32>(select(_e1202_, 0u, _e1209_));
                                                        }
                                                        let _e1213_ = phi_3291_;
                                                        phi_3292_ = _e1213_;
                                                    }
                                                    let _e1215_ = phi_3292_;
                                                    phi_3293_ = _e1215_;
                                                }
                                                let _e1225_ = phi_3293_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3304_ = _e267_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3304_ = _e267_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3304_ = _e267_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3304_ = _e267_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1232_ = phi_3304_;
                                                let _e1233_ = bitcast<u32>(_e1232_);
                                                let _e1234_ = (_e1233_ & 2139095040u);
                                                let _e1235_ = (_e1234_ == 2139095040u);
                                                if _e1235_ {
                                                    if ((_e1233_ & 2147483647u) > 2139095040u) {
                                                        phi_3370_ = 0f;
                                                    } else {
                                                        if ((_e1233_ & 2147483648u) == 0u) {
                                                            phi_3369_ = 1f;
                                                        } else {
                                                            phi_3369_ = 0f;
                                                        }
                                                        let _e1252_ = phi_3369_;
                                                        phi_3370_ = _e1252_;
                                                    }
                                                    let _e1254_ = phi_3370_;
                                                    phi_3429_ = _e1254_;
                                                } else {
                                                    if (_e1232_ < 0f) {
                                                        phi_3428_ = 0f;
                                                    } else {
                                                        if (_e1232_ > 1f) {
                                                            phi_3427_ = 1f;
                                                        } else {
                                                            if _e1235_ {
                                                                phi_3421_ = true;
                                                            } else {
                                                                phi_3421_ = (_e1234_ == 0u);
                                                            }
                                                            let _e1240_ = phi_3421_;
                                                            phi_3427_ = bitcast<f32>(select(_e1233_, 0u, _e1240_));
                                                        }
                                                        let _e1244_ = phi_3427_;
                                                        phi_3428_ = _e1244_;
                                                    }
                                                    let _e1246_ = phi_3428_;
                                                    phi_3429_ = _e1246_;
                                                }
                                                let _e1256_ = phi_3429_;
                                                if _e366_ {
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_3443_ = _e714_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3443_ = _e714_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3443_ = _e714_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3443_ = _e714_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1263_ = phi_3443_;
                                                    let _e1264_ = bitcast<u32>(_e1263_);
                                                    let _e1265_ = (_e1264_ & 2139095040u);
                                                    let _e1266_ = (_e1265_ == 2139095040u);
                                                    if _e1266_ {
                                                        if ((_e1264_ & 2147483647u) > 2139095040u) {
                                                            phi_3510_ = 0f;
                                                        } else {
                                                            if ((_e1264_ & 2147483648u) == 0u) {
                                                                phi_3509_ = 1000000000f;
                                                            } else {
                                                                phi_3509_ = -1000000000f;
                                                            }
                                                            let _e1283_ = phi_3509_;
                                                            phi_3510_ = _e1283_;
                                                        }
                                                        let _e1285_ = phi_3510_;
                                                        phi_3569_ = _e1285_;
                                                    } else {
                                                        if (_e1263_ < -1000000000f) {
                                                            phi_3568_ = -1000000000f;
                                                        } else {
                                                            if (_e1263_ > 1000000000f) {
                                                                phi_3567_ = 1000000000f;
                                                            } else {
                                                                if _e1266_ {
                                                                    phi_3561_ = true;
                                                                } else {
                                                                    phi_3561_ = (_e1265_ == 0u);
                                                                }
                                                                let _e1271_ = phi_3561_;
                                                                phi_3567_ = bitcast<f32>(select(_e1264_, 0u, _e1271_));
                                                            }
                                                            let _e1275_ = phi_3567_;
                                                            phi_3568_ = _e1275_;
                                                        }
                                                        let _e1277_ = phi_3568_;
                                                        phi_3569_ = _e1277_;
                                                    }
                                                    let _e1287_ = phi_3569_;
                                                    phi_3570_ = _e1287_;
                                                } else {
                                                    phi_3570_ = 0f;
                                                }
                                                let _e1289_ = phi_3570_;
                                                if _e366_ {
                                                    if _e157_ {
                                                        phi_3714_ = f32();
                                                    } else {
                                                        switch bitcast<i32>(_e791_) {
                                                            case 0: {
                                                                phi_3587_ = _e728_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3587_ = _e728_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3587_ = _e728_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3587_ = _e728_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1296_ = phi_3587_;
                                                        let _e1297_ = bitcast<u32>(_e1296_);
                                                        let _e1298_ = (_e1297_ & 2139095040u);
                                                        let _e1299_ = (_e1298_ == 2139095040u);
                                                        if _e1299_ {
                                                            if ((_e1297_ & 2147483647u) > 2139095040u) {
                                                                phi_3654_ = 0f;
                                                            } else {
                                                                if ((_e1297_ & 2147483648u) == 0u) {
                                                                    phi_3653_ = 1000000000f;
                                                                } else {
                                                                    phi_3653_ = -1000000000f;
                                                                }
                                                                let _e1316_ = phi_3653_;
                                                                phi_3654_ = _e1316_;
                                                            }
                                                            let _e1318_ = phi_3654_;
                                                            phi_3713_ = _e1318_;
                                                        } else {
                                                            if (_e1296_ < -1000000000f) {
                                                                phi_3712_ = -1000000000f;
                                                            } else {
                                                                if (_e1296_ > 1000000000f) {
                                                                    phi_3711_ = 1000000000f;
                                                                } else {
                                                                    if _e1299_ {
                                                                        phi_3705_ = true;
                                                                    } else {
                                                                        phi_3705_ = (_e1298_ == 0u);
                                                                    }
                                                                    let _e1304_ = phi_3705_;
                                                                    phi_3711_ = bitcast<f32>(select(_e1297_, 0u, _e1304_));
                                                                }
                                                                let _e1308_ = phi_3711_;
                                                                phi_3712_ = _e1308_;
                                                            }
                                                            let _e1310_ = phi_3712_;
                                                            phi_3713_ = _e1310_;
                                                        }
                                                        let _e1320_ = phi_3713_;
                                                        phi_3714_ = _e1320_;
                                                    }
                                                    let _e1322_ = phi_3714_;
                                                    phi_3715_ = _e1322_;
                                                } else {
                                                    phi_3715_ = f32();
                                                }
                                                let _e1324_ = phi_3715_;
                                                let _e1325_ = select(_e1324_, 0f, _e726_);
                                                let _e1330_ = select(0f, _e1289_, (bitcast<f32>((bitcast<u32>(_e1289_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1331_ = (_e1330_ * 499.99997f);
                                                let _e1333_ = select(_e1331_, 0f, (_e1331_ < 0f));
                                                let _e1335_ = select(_e1333_, 1f, (_e1333_ > 1f));
                                                let _e1341_ = (_e1330_ - 0.002f);
                                                if (_e1341_ != _e1341_) {
                                                    phi_8893_ = true;
                                                } else {
                                                    phi_8893_ = (0f >= _e1341_);
                                                }
                                                let _e1345_ = phi_8893_;
                                                let _e1348_ = -(_e1289_);
                                                let _e1353_ = select(0f, _e1348_, (bitcast<f32>((bitcast<u32>(_e1348_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1354_ = (_e1353_ * 499.99997f);
                                                let _e1356_ = select(_e1354_, 0f, (_e1354_ < 0f));
                                                let _e1358_ = select(_e1356_, 1f, (_e1356_ > 1f));
                                                let _e1364_ = (_e1353_ - 0.002f);
                                                if (_e1364_ != _e1364_) {
                                                    phi_8908_ = true;
                                                } else {
                                                    phi_8908_ = (0f >= _e1364_);
                                                }
                                                let _e1368_ = phi_8908_;
                                                let _e1372_ = bitcast<u32>((((0.001f * (((_e1335_ * _e1335_) * _e1335_) * (2f - _e1335_))) + select(_e1341_, 0f, _e1345_)) + ((0.001f * (((_e1358_ * _e1358_) * _e1358_) * (2f - _e1358_))) + select(_e1364_, 0f, _e1368_))));
                                                let _e1373_ = (_e1372_ & 2139095040u);
                                                if (_e1373_ == 2139095040u) {
                                                    phi_3797_ = true;
                                                } else {
                                                    phi_3797_ = (_e1373_ == 0u);
                                                }
                                                let _e1377_ = phi_3797_;
                                                let _e1379_ = bitcast<f32>(select(_e1372_, 0u, _e1377_));
                                                if _e157_ {
                                                    phi_3902_ = 0f;
                                                    phi_3903_ = _e1379_;
                                                } else {
                                                    let _e1384_ = select(0f, _e1325_, (bitcast<f32>((bitcast<u32>(_e1325_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1385_ = (_e1384_ * 499.99997f);
                                                    let _e1387_ = select(_e1385_, 0f, (_e1385_ < 0f));
                                                    let _e1389_ = select(_e1387_, 1f, (_e1387_ > 1f));
                                                    let _e1395_ = (_e1384_ - 0.002f);
                                                    if (_e1395_ != _e1395_) {
                                                        phi_8923_ = true;
                                                    } else {
                                                        phi_8923_ = (0f >= _e1395_);
                                                    }
                                                    let _e1399_ = phi_8923_;
                                                    let _e1402_ = -(_e1325_);
                                                    let _e1407_ = select(0f, _e1402_, (bitcast<f32>((bitcast<u32>(_e1402_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1408_ = (_e1407_ * 499.99997f);
                                                    let _e1410_ = select(_e1408_, 0f, (_e1408_ < 0f));
                                                    let _e1412_ = select(_e1410_, 1f, (_e1410_ > 1f));
                                                    let _e1418_ = (_e1407_ - 0.002f);
                                                    if (_e1418_ != _e1418_) {
                                                        phi_8938_ = true;
                                                    } else {
                                                        phi_8938_ = (0f >= _e1418_);
                                                    }
                                                    let _e1422_ = phi_8938_;
                                                    let _e1426_ = bitcast<u32>((((0.001f * (((_e1389_ * _e1389_) * _e1389_) * (2f - _e1389_))) + select(_e1395_, 0f, _e1399_)) + ((0.001f * (((_e1412_ * _e1412_) * _e1412_) * (2f - _e1412_))) + select(_e1418_, 0f, _e1422_))));
                                                    let _e1427_ = (_e1426_ & 2139095040u);
                                                    if (_e1427_ == 2139095040u) {
                                                        phi_3882_ = true;
                                                    } else {
                                                        phi_3882_ = (_e1427_ == 0u);
                                                    }
                                                    let _e1431_ = phi_3882_;
                                                    let _e1433_ = bitcast<f32>(select(_e1426_, 0u, _e1431_));
                                                    let _e1435_ = (0.5f * (_e1379_ + _e1433_));
                                                    if (_e915_ >= 1f) {
                                                        phi_3900_ = _e1435_;
                                                        phi_3901_ = _e1435_;
                                                    } else {
                                                        phi_3900_ = (_e1433_ + (_e915_ * (_e1435_ - _e1433_)));
                                                        phi_3901_ = (_e1379_ + (_e915_ * (_e1435_ - _e1379_)));
                                                    }
                                                    let _e1444_ = phi_3900_;
                                                    let _e1446_ = phi_3901_;
                                                    phi_3902_ = _e1444_;
                                                    phi_3903_ = _e1446_;
                                                }
                                                let _e1448_ = phi_3902_;
                                                let _e1450_ = phi_3903_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3914_ = _e743_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3914_ = _e743_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3914_ = _e743_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3914_ = _e743_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1457_ = phi_3914_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3925_ = _e787_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3925_ = _e787_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3925_ = _e787_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3925_ = _e787_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1464_ = phi_3925_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3936_ = _e783_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3936_ = _e783_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3936_ = _e783_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3936_ = _e783_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1471_ = phi_3936_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3947_ = _e779_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3947_ = _e779_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3947_ = _e779_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3947_ = _e779_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1478_ = phi_3947_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_3958_ = _e775_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3958_ = _e775_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3958_ = _e775_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3958_ = _e775_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1485_ = phi_3958_;
                                                let _e1486_ = (1f - _e822_);
                                                if _e366_ {
                                                    phi_3969_ = type_20_(_e822_, (_e1486_ * ((_e853_ * _e1289_) + (_e884_ * _e1450_))));
                                                } else {
                                                    phi_3969_ = type_20_(1f, 0f);
                                                }
                                                let _e1493_ = phi_3969_;
                                                let _e1496_ = (_e132_ & 255u);
                                                let _e1497_ = (_e1496_ < 512u);
                                                if _e1497_ {
                                                } else {
                                                    phi_9956_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1496_] = _e1493_.member;
                                                let _e1499_ = (256u + _e1496_);
                                                let _e1500_ = (_e1499_ < 512u);
                                                if _e1500_ {
                                                } else {
                                                    phi_9956_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1499_] = _e1493_.member_1_;
                                                workgroupBarrier();
                                                phi_3988_ = 1u;
                                                phi_3991_ = _e1493_;
                                                loop {
                                                    let _e1503_ = phi_3988_;
                                                    let _e1505_ = phi_3991_;
                                                    local = _e1505_;
                                                    local_1_ = _e1505_;
                                                    let _e1506_ = (_e1503_ < 256u);
                                                    if _e1506_ {
                                                        if (_e1496_ >= _e1503_) {
                                                            let _e1509_ = ((_e1496_ - _e1503_) & 255u);
                                                            if (_e1509_ < 512u) {
                                                            } else {
                                                                phi_9243_ = true;
                                                                break;
                                                            }
                                                            let _e1512_ = scan_scratch[_e1509_];
                                                            let _e1513_ = (256u + _e1509_);
                                                            if (_e1513_ < 512u) {
                                                            } else {
                                                                phi_9243_ = true;
                                                                break;
                                                            }
                                                            let _e1516_ = scan_scratch[_e1513_];
                                                            phi_4029_ = type_20_((_e1505_.member * _e1512_), ((_e1505_.member * _e1516_) + _e1505_.member_1_));
                                                        } else {
                                                            phi_4029_ = _e1505_;
                                                        }
                                                        let _e1524_ = phi_4029_;
                                                        workgroupBarrier();
                                                        if _e1497_ {
                                                        } else {
                                                            phi_9243_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1496_] = _e1524_.member;
                                                        if _e1500_ {
                                                        } else {
                                                            phi_9243_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1499_] = _e1524_.member_1_;
                                                        workgroupBarrier();
                                                        phi_3989_ = (_e1503_ << bitcast<u32>(1i));
                                                        phi_3992_ = _e1524_;
                                                    } else {
                                                        phi_3989_ = u32();
                                                        phi_3992_ = type_20_();
                                                    }
                                                    let _e1530_ = phi_3989_;
                                                    let _e1532_ = phi_3992_;
                                                    phi_3988_ = _e1530_;
                                                    phi_3991_ = _e1532_;
                                                    phi_9243_ = _e763_;
                                                    if !(_e1506_) {
                                                        break;
                                                    }
                                                }
                                                let _e1535_ = phi_9243_;
                                                phi_9956_ = _e1535_;
                                                if _e1535_ {
                                                    break;
                                                }
                                                let _e1537_ = local;
                                                let _e1540_ = local_1_;
                                                let _e1544_ = bitcast<u32>(((_e1537_.member * _e1464_) + _e1540_.member_1_));
                                                let _e1545_ = (_e1544_ & 2139095040u);
                                                if (_e1545_ == 2139095040u) {
                                                    phi_4063_ = true;
                                                } else {
                                                    phi_4063_ = (_e1545_ == 0u);
                                                }
                                                let _e1549_ = phi_4063_;
                                                let _e1551_ = bitcast<f32>(select(_e1544_, 0u, _e1549_));
                                                let _e1552_ = (_e372_ > 0u);
                                                if _e1552_ {
                                                    if (_e372_ <= 256u) {
                                                        phi_4078_ = (_e372_ - 1u);
                                                    } else {
                                                        phi_4078_ = 255u;
                                                    }
                                                    let _e1556_ = phi_4078_;
                                                    if (_e1556_ < 512u) {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    let _e1559_ = scan_scratch[_e1556_];
                                                    let _e1560_ = (256u + _e1556_);
                                                    if (_e1560_ < 512u) {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    let _e1563_ = scan_scratch[_e1560_];
                                                    let _e1566_ = bitcast<u32>(((_e1559_ * _e1464_) + _e1563_));
                                                    let _e1567_ = (_e1566_ & 2139095040u);
                                                    if (_e1567_ == 2139095040u) {
                                                        phi_4106_ = true;
                                                    } else {
                                                        phi_4106_ = (_e1567_ == 0u);
                                                    }
                                                    let _e1571_ = phi_4106_;
                                                    phi_4112_ = bitcast<f32>(select(_e1566_, 0u, _e1571_));
                                                } else {
                                                    phi_4112_ = _e1464_;
                                                }
                                                let _e1575_ = phi_4112_;
                                                workgroupBarrier();
                                                let _e1576_ = bitcast<u32>(_e1551_);
                                                let _e1577_ = (_e1576_ & 2139095040u);
                                                let _e1578_ = (_e1577_ == 2139095040u);
                                                if _e1578_ {
                                                    if ((_e1576_ & 2147483647u) > 2139095040u) {
                                                        phi_4179_ = 0f;
                                                    } else {
                                                        if ((_e1576_ & 2147483648u) == 0u) {
                                                            phi_4178_ = 1000000000f;
                                                        } else {
                                                            phi_4178_ = -1000000000f;
                                                        }
                                                        let _e1595_ = phi_4178_;
                                                        phi_4179_ = _e1595_;
                                                    }
                                                    let _e1597_ = phi_4179_;
                                                    phi_4238_ = _e1597_;
                                                } else {
                                                    if (_e1551_ < -1000000000f) {
                                                        phi_4237_ = -1000000000f;
                                                    } else {
                                                        if (_e1551_ > 1000000000f) {
                                                            phi_4236_ = 1000000000f;
                                                        } else {
                                                            if _e1578_ {
                                                                phi_4230_ = true;
                                                            } else {
                                                                phi_4230_ = (_e1577_ == 0u);
                                                            }
                                                            let _e1583_ = phi_4230_;
                                                            phi_4236_ = bitcast<f32>(select(_e1576_, 0u, _e1583_));
                                                        }
                                                        let _e1587_ = phi_4236_;
                                                        phi_4237_ = _e1587_;
                                                    }
                                                    let _e1589_ = phi_4237_;
                                                    phi_4238_ = _e1589_;
                                                }
                                                let _e1599_ = phi_4238_;
                                                let _e1600_ = bitcast<u32>(_e1575_);
                                                let _e1601_ = (_e1600_ & 2139095040u);
                                                let _e1602_ = (_e1601_ == 2139095040u);
                                                if _e1602_ {
                                                    if ((_e1600_ & 2147483647u) > 2139095040u) {
                                                        phi_4305_ = 0f;
                                                    } else {
                                                        if ((_e1600_ & 2147483648u) == 0u) {
                                                            phi_4304_ = 1000000000f;
                                                        } else {
                                                            phi_4304_ = -1000000000f;
                                                        }
                                                        let _e1619_ = phi_4304_;
                                                        phi_4305_ = _e1619_;
                                                    }
                                                    let _e1621_ = phi_4305_;
                                                    phi_4364_ = _e1621_;
                                                } else {
                                                    if (_e1575_ < -1000000000f) {
                                                        phi_4363_ = -1000000000f;
                                                    } else {
                                                        if (_e1575_ > 1000000000f) {
                                                            phi_4362_ = 1000000000f;
                                                        } else {
                                                            if _e1602_ {
                                                                phi_4356_ = true;
                                                            } else {
                                                                phi_4356_ = (_e1601_ == 0u);
                                                            }
                                                            let _e1607_ = phi_4356_;
                                                            phi_4362_ = bitcast<f32>(select(_e1600_, 0u, _e1607_));
                                                        }
                                                        let _e1611_ = phi_4362_;
                                                        phi_4363_ = _e1611_;
                                                    }
                                                    let _e1613_ = phi_4363_;
                                                    phi_4364_ = _e1613_;
                                                }
                                                let _e1623_ = phi_4364_;
                                                if _e366_ {
                                                    let _e1624_ = bitcast<u32>(_e1457_);
                                                    let _e1625_ = (_e1624_ & 2139095040u);
                                                    let _e1626_ = (_e1625_ == 2139095040u);
                                                    if _e1626_ {
                                                        if ((_e1624_ & 2147483647u) > 2139095040u) {
                                                            phi_4434_ = 0f;
                                                        } else {
                                                            if ((_e1624_ & 2147483648u) == 0u) {
                                                                phi_4433_ = 64f;
                                                            } else {
                                                                phi_4433_ = -64f;
                                                            }
                                                            let _e1643_ = phi_4433_;
                                                            phi_4434_ = _e1643_;
                                                        }
                                                        let _e1645_ = phi_4434_;
                                                        phi_4493_ = _e1645_;
                                                    } else {
                                                        if (_e1457_ < -64f) {
                                                            phi_4492_ = -64f;
                                                        } else {
                                                            if (_e1457_ > 64f) {
                                                                phi_4491_ = 64f;
                                                            } else {
                                                                if _e1626_ {
                                                                    phi_4485_ = true;
                                                                } else {
                                                                    phi_4485_ = (_e1625_ == 0u);
                                                                }
                                                                let _e1631_ = phi_4485_;
                                                                phi_4491_ = bitcast<f32>(select(_e1624_, 0u, _e1631_));
                                                            }
                                                            let _e1635_ = phi_4491_;
                                                            phi_4492_ = _e1635_;
                                                        }
                                                        let _e1637_ = phi_4492_;
                                                        phi_4493_ = _e1637_;
                                                    }
                                                    let _e1647_ = phi_4493_;
                                                    let _e1648_ = bitcast<u32>(_e1599_);
                                                    let _e1649_ = (_e1648_ & 2139095040u);
                                                    let _e1650_ = (_e1649_ == 2139095040u);
                                                    if _e1650_ {
                                                        if ((_e1648_ & 2147483647u) > 2139095040u) {
                                                            phi_4559_ = 0f;
                                                        } else {
                                                            if ((_e1648_ & 2147483648u) == 0u) {
                                                                phi_4558_ = 1000000000f;
                                                            } else {
                                                                phi_4558_ = 0f;
                                                            }
                                                            let _e1667_ = phi_4558_;
                                                            phi_4559_ = _e1667_;
                                                        }
                                                        let _e1669_ = phi_4559_;
                                                        phi_4618_ = _e1669_;
                                                    } else {
                                                        if (_e1599_ < 0f) {
                                                            phi_4617_ = 0f;
                                                        } else {
                                                            if (_e1599_ > 1000000000f) {
                                                                phi_4616_ = 1000000000f;
                                                            } else {
                                                                if _e1650_ {
                                                                    phi_4610_ = true;
                                                                } else {
                                                                    phi_4610_ = (_e1649_ == 0u);
                                                                }
                                                                let _e1655_ = phi_4610_;
                                                                phi_4616_ = bitcast<f32>(select(_e1648_, 0u, _e1655_));
                                                            }
                                                            let _e1659_ = phi_4616_;
                                                            phi_4617_ = _e1659_;
                                                        }
                                                        let _e1661_ = phi_4617_;
                                                        phi_4618_ = _e1661_;
                                                    }
                                                    let _e1671_ = phi_4618_;
                                                    let _e1672_ = (_e1671_ - _e946_);
                                                    let _e1675_ = (select(0f, _e1672_, (_e1672_ > 0f)) + _e977_);
                                                    let _e1676_ = bitcast<u32>(_e1675_);
                                                    if ((_e1676_ & 2147483647u) > 2139095040u) {
                                                        phi_4679_ = f32();
                                                        phi_4680_ = true;
                                                    } else {
                                                        let _e1679_ = (_e1675_ <= 0f);
                                                        if _e1679_ {
                                                            phi_4678_ = f32();
                                                        } else {
                                                            let _e1680_ = (_e1676_ & 2139095040u);
                                                            if (_e1680_ != 2139095040u) {
                                                                let _e1682_ = (_e1680_ == 0u);
                                                                if _e1682_ {
                                                                    phi_4656_ = bitcast<u32>((_e1675_ * 16777216f));
                                                                } else {
                                                                    phi_4656_ = _e1676_;
                                                                }
                                                                let _e1686_ = phi_4656_;
                                                                let _e1696_ = bitcast<f32>(((_e1686_ & 8388607u) | 1065353216u));
                                                                let _e1697_ = (_e1696_ - 1f);
                                                                phi_4677_ = ((f32(((bitcast<i32>(((_e1686_ >> bitcast<u32>(23u)) & 255u)) - 127i) + select(0i, -24i, _e1682_))) + _e1697_) + ((_e1697_ * (2f - _e1696_)) * (0.4407808f + (_e1697_ * (-0.24266946f + (_e1697_ * 0.08161574f))))));
                                                            } else {
                                                                phi_4677_ = 128f;
                                                            }
                                                            let _e1709_ = phi_4677_;
                                                            phi_4678_ = _e1709_;
                                                        }
                                                        let _e1711_ = phi_4678_;
                                                        phi_4679_ = _e1711_;
                                                        phi_4680_ = _e1679_;
                                                    }
                                                    let _e1713_ = phi_4679_;
                                                    let _e1715_ = phi_4680_;
                                                    let _e1717_ = (select(_e1713_, -126f, _e1715_) - _e1008_);
                                                    let _e1721_ = (_e1070_ - (_e1039_ * select(0f, _e1717_, (_e1717_ > 0f))));
                                                    let _e1722_ = bitcast<u32>(_e1721_);
                                                    let _e1723_ = (_e1722_ & 2139095040u);
                                                    let _e1724_ = (_e1723_ == 2139095040u);
                                                    if _e1724_ {
                                                        if ((_e1722_ & 2147483647u) > 2139095040u) {
                                                            phi_4758_ = 0f;
                                                        } else {
                                                            if ((_e1722_ & 2147483648u) == 0u) {
                                                                phi_4757_ = 4f;
                                                            } else {
                                                                phi_4757_ = -5f;
                                                            }
                                                            let _e1741_ = phi_4757_;
                                                            phi_4758_ = _e1741_;
                                                        }
                                                        let _e1743_ = phi_4758_;
                                                        phi_4817_ = _e1743_;
                                                    } else {
                                                        if (_e1721_ < -5f) {
                                                            phi_4816_ = -5f;
                                                        } else {
                                                            if (_e1721_ > 4f) {
                                                                phi_4815_ = 4f;
                                                            } else {
                                                                if _e1724_ {
                                                                    phi_4809_ = true;
                                                                } else {
                                                                    phi_4809_ = (_e1723_ == 0u);
                                                                }
                                                                let _e1729_ = phi_4809_;
                                                                phi_4815_ = bitcast<f32>(select(_e1722_, 0u, _e1729_));
                                                            }
                                                            let _e1733_ = phi_4815_;
                                                            phi_4816_ = _e1733_;
                                                        }
                                                        let _e1735_ = phi_4816_;
                                                        phi_4817_ = _e1735_;
                                                    }
                                                    let _e1745_ = phi_4817_;
                                                    let _e1747_ = select(-5f, _e1745_, (_e1745_ >= -5f));
                                                    let _e1749_ = select(5f, _e1747_, (_e1747_ <= 5f));
                                                    let _e1751_ = bitcast<u32>((_e1749_ + 12582912f));
                                                    let _e1755_ = (_e1749_ - f32((bitcast<i32>(_e1751_) - 1262485504i)));
                                                    let _e1776_ = ((((bitcast<f32>(((_e1751_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1755_)) * _e1755_)) * _e1755_)) * _e1755_)) * _e1755_))) * (1f + (_e1101_ * _e1647_))) * _e1289_) + (_e1132_ * _e1599_));
                                                    let _e1777_ = bitcast<u32>(_e1776_);
                                                    let _e1778_ = (_e1777_ & 2139095040u);
                                                    let _e1779_ = (_e1778_ == 2139095040u);
                                                    if _e1779_ {
                                                        if ((_e1777_ & 2147483647u) > 2139095040u) {
                                                            phi_4920_ = 0f;
                                                        } else {
                                                            if ((_e1777_ & 2147483648u) == 0u) {
                                                                phi_4919_ = 1000000000f;
                                                            } else {
                                                                phi_4919_ = -1000000000f;
                                                            }
                                                            let _e1796_ = phi_4919_;
                                                            phi_4920_ = _e1796_;
                                                        }
                                                        let _e1798_ = phi_4920_;
                                                        phi_4979_ = _e1798_;
                                                    } else {
                                                        if (_e1776_ < -1000000000f) {
                                                            phi_4978_ = -1000000000f;
                                                        } else {
                                                            if (_e1776_ > 1000000000f) {
                                                                phi_4977_ = 1000000000f;
                                                            } else {
                                                                if _e1779_ {
                                                                    phi_4971_ = true;
                                                                } else {
                                                                    phi_4971_ = (_e1778_ == 0u);
                                                                }
                                                                let _e1784_ = phi_4971_;
                                                                phi_4977_ = bitcast<f32>(select(_e1777_, 0u, _e1784_));
                                                            }
                                                            let _e1788_ = phi_4977_;
                                                            phi_4978_ = _e1788_;
                                                        }
                                                        let _e1790_ = phi_4978_;
                                                        phi_4979_ = _e1790_;
                                                    }
                                                    let _e1800_ = phi_4979_;
                                                    phi_4980_ = _e1800_;
                                                } else {
                                                    phi_4980_ = 0f;
                                                }
                                                let _e1802_ = phi_4980_;
                                                let _e1803_ = bitcast<u32>(_e1802_);
                                                let _e1804_ = (_e1803_ & 2139095040u);
                                                let _e1805_ = (_e1804_ == 2139095040u);
                                                if _e1805_ {
                                                    if ((_e1803_ & 2147483647u) > 2139095040u) {
                                                        phi_5047_ = 0f;
                                                    } else {
                                                        if ((_e1803_ & 2147483648u) == 0u) {
                                                            phi_5046_ = 1000000f;
                                                        } else {
                                                            phi_5046_ = -1000000f;
                                                        }
                                                        let _e1822_ = phi_5046_;
                                                        phi_5047_ = _e1822_;
                                                    }
                                                    let _e1824_ = phi_5047_;
                                                    phi_5106_ = _e1824_;
                                                } else {
                                                    if (_e1802_ < -1000000f) {
                                                        phi_5105_ = -1000000f;
                                                    } else {
                                                        if (_e1802_ > 1000000f) {
                                                            phi_5104_ = 1000000f;
                                                        } else {
                                                            if _e1805_ {
                                                                phi_5098_ = true;
                                                            } else {
                                                                phi_5098_ = (_e1804_ == 0u);
                                                            }
                                                            let _e1810_ = phi_5098_;
                                                            phi_5104_ = bitcast<f32>(select(_e1803_, 0u, _e1810_));
                                                        }
                                                        let _e1814_ = phi_5104_;
                                                        phi_5105_ = _e1814_;
                                                    }
                                                    let _e1816_ = phi_5105_;
                                                    phi_5106_ = _e1816_;
                                                }
                                                let _e1826_ = phi_5106_;
                                                let _e1827_ = (_e1826_ * _e1163_);
                                                let _e1832_ = select(0f, _e1827_, (bitcast<f32>((bitcast<u32>(_e1827_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1834_ = select(_e1832_, -4096f, (_e1832_ < -4096f));
                                                let _e1836_ = select(_e1834_, 4096f, (_e1834_ > 4096f));
                                                let _e1837_ = (_e372_ == 0u);
                                                if _e1837_ {
                                                    phi_5142_ = 0u;
                                                } else {
                                                    if (_e372_ <= 256u) {
                                                        phi_5141_ = (_e372_ - 1u);
                                                    } else {
                                                        phi_5141_ = 255u;
                                                    }
                                                    let _e1841_ = phi_5141_;
                                                    phi_5142_ = _e1841_;
                                                }
                                                let _e1843_ = phi_5142_;
                                                let _e1844_ = (_e132_ < 512u);
                                                if _e1844_ {
                                                } else {
                                                    phi_9956_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e132_] = _e1826_;
                                                let _e1846_ = (256u + _e132_);
                                                let _e1847_ = (_e1846_ < 512u);
                                                if _e1847_ {
                                                } else {
                                                    phi_9956_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1846_] = _e1836_;
                                                let _e1849_ = (_e132_ == 0u);
                                                if _e1849_ {
                                                    let _e1850_ = bitcast<u32>(_e1478_);
                                                    let _e1851_ = (_e1850_ & 2139095040u);
                                                    let _e1852_ = (_e1851_ == 2139095040u);
                                                    if _e1852_ {
                                                        if ((_e1850_ & 2147483647u) > 2139095040u) {
                                                            phi_5226_ = 0f;
                                                        } else {
                                                            if ((_e1850_ & 2147483648u) == 0u) {
                                                                phi_5225_ = 1000000f;
                                                            } else {
                                                                phi_5225_ = -1000000f;
                                                            }
                                                            let _e1869_ = phi_5225_;
                                                            phi_5226_ = _e1869_;
                                                        }
                                                        let _e1871_ = phi_5226_;
                                                        phi_5285_ = _e1871_;
                                                    } else {
                                                        if (_e1478_ < -1000000f) {
                                                            phi_5284_ = -1000000f;
                                                        } else {
                                                            if (_e1478_ > 1000000f) {
                                                                phi_5283_ = 1000000f;
                                                            } else {
                                                                if _e1852_ {
                                                                    phi_5277_ = true;
                                                                } else {
                                                                    phi_5277_ = (_e1851_ == 0u);
                                                                }
                                                                let _e1857_ = phi_5277_;
                                                                phi_5283_ = bitcast<f32>(select(_e1850_, 0u, _e1857_));
                                                            }
                                                            let _e1861_ = phi_5283_;
                                                            phi_5284_ = _e1861_;
                                                        }
                                                        let _e1863_ = phi_5284_;
                                                        phi_5285_ = _e1863_;
                                                    }
                                                    let _e1873_ = phi_5285_;
                                                    halo[0] = _e1873_;
                                                    let _e1879_ = select(0f, _e1471_, (bitcast<f32>((bitcast<u32>(_e1471_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1881_ = select(_e1879_, -4096f, (_e1879_ < -4096f));
                                                    halo[1] = select(_e1881_, 4096f, (_e1881_ > 4096f));
                                                }
                                                workgroupBarrier();
                                                if _e1849_ {
                                                    let _e1891_ = halo[0];
                                                    phi_5327_ = _e1891_;
                                                } else {
                                                    let _e1886_ = ((_e132_ - 1u) & 255u);
                                                    if (_e1886_ < 512u) {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    let _e1889_ = scan_scratch[_e1886_];
                                                    phi_5327_ = _e1889_;
                                                }
                                                let _e1893_ = phi_5327_;
                                                if _e1849_ {
                                                    let _e1901_ = halo[1];
                                                    phi_5344_ = _e1901_;
                                                } else {
                                                    let _e1896_ = (256u + ((_e132_ - 1u) & 255u));
                                                    if (_e1896_ < 512u) {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    let _e1899_ = scan_scratch[_e1896_];
                                                    phi_5344_ = _e1899_;
                                                }
                                                let _e1903_ = phi_5344_;
                                                if _e1552_ {
                                                    if (_e1843_ < 512u) {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    let _e1908_ = scan_scratch[_e1843_];
                                                    phi_5358_ = _e1908_;
                                                } else {
                                                    let _e1905_ = halo[0];
                                                    phi_5358_ = _e1905_;
                                                }
                                                let _e1910_ = phi_5358_;
                                                if _e1552_ {
                                                    let _e1913_ = (256u + _e1843_);
                                                    if (_e1913_ < 512u) {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    let _e1916_ = scan_scratch[_e1913_];
                                                    phi_5373_ = _e1916_;
                                                } else {
                                                    let _e1912_ = halo[1];
                                                    phi_5373_ = _e1912_;
                                                }
                                                let _e1918_ = phi_5373_;
                                                workgroupBarrier();
                                                if _e366_ {
                                                    let _e1923_ = select(0f, _e1903_, (bitcast<f32>((bitcast<u32>(_e1903_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1925_ = select(_e1923_, -4096f, (_e1923_ < -4096f));
                                                    let _e1927_ = select(_e1925_, 4096f, (_e1925_ > 4096f));
                                                    let _e1932_ = select(0f, _e1836_, (bitcast<f32>((bitcast<u32>(_e1836_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1934_ = select(_e1932_, -4096f, (_e1932_ < -4096f));
                                                    let _e1936_ = select(_e1934_, 4096f, (_e1934_ > 4096f));
                                                    let _e1937_ = (_e1936_ * _e1936_);
                                                    let _e1938_ = (_e1927_ * _e1927_);
                                                    let _e1939_ = (1f + _e1937_);
                                                    let _e1940_ = (1f + _e1938_);
                                                    if (_e1939_ != _e1939_) {
                                                        phi_8953_ = true;
                                                    } else {
                                                        phi_8953_ = (0.000000000001f >= _e1939_);
                                                    }
                                                    let _e1944_ = phi_8953_;
                                                    let _e1945_ = select(_e1939_, 0.000000000001f, _e1944_);
                                                    let _e1946_ = (0.5f * _e1945_);
                                                    let _e1951_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e1945_) >> bitcast<u32>(1i))));
                                                    let _e1955_ = (_e1951_ * (1.5f - (_e1946_ * (_e1951_ * _e1951_))));
                                                    let _e1959_ = (_e1955_ * (1.5f - (_e1946_ * (_e1955_ * _e1955_))));
                                                    let _e1963_ = (_e1959_ * (1.5f - (_e1946_ * (_e1959_ * _e1959_))));
                                                    if (_e1940_ != _e1940_) {
                                                        phi_8968_ = true;
                                                    } else {
                                                        phi_8968_ = (0.000000000001f >= _e1940_);
                                                    }
                                                    let _e1967_ = phi_8968_;
                                                    let _e1968_ = select(_e1940_, 0.000000000001f, _e1967_);
                                                    let _e1969_ = (0.5f * _e1968_);
                                                    let _e1974_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e1968_) >> bitcast<u32>(1i))));
                                                    let _e1978_ = (_e1974_ * (1.5f - (_e1969_ * (_e1974_ * _e1974_))));
                                                    let _e1982_ = (_e1978_ * (1.5f - (_e1969_ * (_e1978_ * _e1978_))));
                                                    let _e1986_ = (_e1982_ * (1.5f - (_e1969_ * (_e1982_ * _e1982_))));
                                                    let _e1987_ = (_e1939_ * _e1963_);
                                                    let _e1988_ = (_e1940_ * _e1986_);
                                                    let _e1989_ = (_e1987_ + 1f);
                                                    let _e1992_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1989_)));
                                                    let _e1996_ = (_e1992_ + (_e1992_ * (1f - (_e1989_ * _e1992_))));
                                                    let _e2000_ = (_e1996_ + (_e1996_ * (1f - (_e1989_ * _e1996_))));
                                                    let _e2005_ = (_e1937_ * (_e2000_ + (_e2000_ * (1f - (_e1989_ * _e2000_)))));
                                                    let _e2006_ = (_e1988_ + 1f);
                                                    let _e2009_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2006_)));
                                                    let _e2013_ = (_e2009_ + (_e2009_ * (1f - (_e2006_ * _e2009_))));
                                                    let _e2017_ = (_e2013_ + (_e2013_ * (1f - (_e2006_ * _e2013_))));
                                                    let _e2022_ = (_e1938_ * (_e2017_ + (_e2017_ * (1f - (_e2006_ * _e2017_)))));
                                                    let _e2023_ = (_e1987_ + _e1988_);
                                                    let _e2026_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2023_)));
                                                    let _e2030_ = (_e2026_ + (_e2026_ * (1f - (_e2023_ * _e2026_))));
                                                    let _e2034_ = (_e2030_ + (_e2030_ * (1f - (_e2023_ * _e2030_))));
                                                    let _e2038_ = (_e2034_ + (_e2034_ * (1f - (_e2023_ * _e2034_))));
                                                    let _e2044_ = (((_e1936_ + _e1927_) * _e2038_) * (1f + (0.5f * (_e1963_ * _e1986_))));
                                                    let _e2045_ = (_e2005_ + _e2022_);
                                                    let _e2056_ = ((((((_e2045_ * (2f + _e2045_)) + ((_e2005_ * _e2022_) * (1f + _e2045_))) + (_e1936_ * _e1927_)) * _e2038_) * _e1963_) * _e1986_);
                                                    let _e2059_ = bitcast<f32>((bitcast<u32>(_e1927_) & 2147483647u));
                                                    let _e2062_ = bitcast<f32>((bitcast<u32>(_e1936_) & 2147483647u));
                                                    let _e2063_ = (_e2059_ != _e2059_);
                                                    if _e2063_ {
                                                        phi_8983_ = true;
                                                    } else {
                                                        phi_8983_ = (_e2062_ >= _e2059_);
                                                    }
                                                    let _e2066_ = phi_8983_;
                                                    if (select(_e2059_, _e2062_, _e2066_) <= 0f) {
                                                        phi_5579_ = 0f;
                                                        phi_5580_ = 0f;
                                                    } else {
                                                        let _e2070_ = select(_e2044_, -1f, (_e2044_ < -1f));
                                                        let _e2074_ = select(_e2056_, 0f, (_e2056_ < 0f));
                                                        phi_5579_ = select(_e2074_, 1f, (_e2074_ > 1f));
                                                        phi_5580_ = select(_e2070_, 1f, (_e2070_ > 1f));
                                                    }
                                                    let _e2078_ = phi_5579_;
                                                    let _e2080_ = phi_5580_;
                                                    if (_e1225_ > 0f) {
                                                        if _e2063_ {
                                                            phi_8998_ = true;
                                                        } else {
                                                            phi_8998_ = (_e2062_ >= _e2059_);
                                                        }
                                                        let _e2084_ = phi_8998_;
                                                        let _e2085_ = select(_e2059_, _e2062_, _e2084_);
                                                        if (_e2085_ <= 0f) {
                                                            phi_5813_ = type_21_(0f, 0f, 0f);
                                                            phi_5814_ = type_21_();
                                                            phi_5815_ = true;
                                                        } else {
                                                            let _e2087_ = (_e1927_ != _e1927_);
                                                            if _e2087_ {
                                                                phi_9013_ = true;
                                                            } else {
                                                                phi_9013_ = (_e1936_ <= _e1927_);
                                                            }
                                                            let _e2090_ = phi_9013_;
                                                            let _e2091_ = select(_e1927_, _e1936_, _e2090_);
                                                            if _e2087_ {
                                                                phi_9028_ = true;
                                                            } else {
                                                                phi_9028_ = (_e1936_ >= _e1927_);
                                                            }
                                                            let _e2094_ = phi_9028_;
                                                            let _e2095_ = select(_e1927_, _e1936_, _e2094_);
                                                            let _e2097_ = select(_e2091_, -1f, (_e2091_ < -1f));
                                                            let _e2099_ = select(_e2097_, 1f, (_e2097_ > 1f));
                                                            let _e2101_ = select(_e2095_, -1f, (_e2095_ < -1f));
                                                            let _e2103_ = select(_e2101_, 1f, (_e2101_ > 1f));
                                                            let _e2104_ = (_e2103_ - _e2099_);
                                                            if (_e2104_ != _e2104_) {
                                                                phi_9043_ = true;
                                                            } else {
                                                                phi_9043_ = (0f >= _e2104_);
                                                            }
                                                            let _e2108_ = phi_9043_;
                                                            let _e2109_ = select(_e2104_, 0f, _e2108_);
                                                            let _e2110_ = (_e2103_ + _e2099_);
                                                            let _e2111_ = (0.5f * _e2110_);
                                                            let _e2112_ = (0.5f * _e2104_);
                                                            let _e2113_ = (_e2111_ * _e2111_);
                                                            let _e2114_ = (_e2112_ * _e2112_);
                                                            let _e2116_ = (1f - (_e2113_ + _e2114_));
                                                            let _e2120_ = ((_e2116_ * _e2116_) + ((4f * _e2113_) * _e2114_));
                                                            let _e2121_ = (_e2111_ * _e2116_);
                                                            let _e2122_ = (_e2121_ * _e2120_);
                                                            if (_e2085_ <= 1f) {
                                                                let _e2194_ = (2f * _e2113_);
                                                                let _e2200_ = (((_e2116_ - _e2194_) * _e2120_) + (_e2121_ * ((_e2110_ * 2f) * ((2f * _e2114_) - _e2116_))));
                                                                let _e2208_ = (select(-1f, 1f, (_e1936_ >= _e1927_)) * (_e2111_ * (((_e2104_ * -1f) * _e2120_) + (_e2116_ * ((_e2104_ * 2f) * (_e2194_ - _e2116_))))));
                                                                let _e2213_ = bitcast<u32>(_e2122_);
                                                                let _e2214_ = (_e2213_ & 2139095040u);
                                                                if (_e2214_ == 2139095040u) {
                                                                    phi_5735_ = true;
                                                                } else {
                                                                    phi_5735_ = (_e2214_ == 0u);
                                                                }
                                                                let _e2218_ = phi_5735_;
                                                                phi_5807_ = type_21_(bitcast<f32>(select(_e2213_, 0u, _e2218_)), (0.5f * (_e2200_ - _e2208_)), (0.5f * (_e2200_ + _e2208_)));
                                                                phi_5808_ = type_21_();
                                                                phi_5809_ = true;
                                                            } else {
                                                                let _e2124_ = (_e2095_ - _e2091_);
                                                                if (_e2109_ <= 0f) {
                                                                    phi_5800_ = type_21_();
                                                                    phi_5801_ = true;
                                                                } else {
                                                                    let _e2126_ = (_e2124_ <= 0.000001f);
                                                                    if _e2126_ {
                                                                        phi_5799_ = type_21_();
                                                                    } else {
                                                                        if (_e2124_ != _e2124_) {
                                                                            phi_9058_ = true;
                                                                        } else {
                                                                            phi_9058_ = (0.000001f >= _e2124_);
                                                                        }
                                                                        let _e2130_ = phi_9058_;
                                                                        let _e2131_ = select(_e2124_, 0.000001f, _e2130_);
                                                                        let _e2134_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2131_)));
                                                                        let _e2138_ = (_e2134_ + (_e2134_ * (1f - (_e2131_ * _e2134_))));
                                                                        let _e2142_ = (_e2138_ + (_e2138_ * (1f - (_e2131_ * _e2138_))));
                                                                        let _e2146_ = (_e2142_ + (_e2142_ * (1f - (_e2131_ * _e2142_))));
                                                                        let _e2148_ = (_e2122_ * (_e2109_ * _e2146_));
                                                                        if ((_e1936_ - _e1927_) >= 0f) {
                                                                            phi_5775_ = _e2146_;
                                                                        } else {
                                                                            phi_5775_ = -(_e2146_);
                                                                        }
                                                                        let _e2153_ = phi_5775_;
                                                                        if (_e2062_ >= 1f) {
                                                                            phi_9077_ = 0f;
                                                                        } else {
                                                                            let _e2155_ = (1f - _e1937_);
                                                                            phi_9077_ = (((_e1936_ * _e2155_) * _e2155_) * _e2155_);
                                                                        }
                                                                        let _e2160_ = phi_9077_;
                                                                        if (_e2059_ >= 1f) {
                                                                            phi_9092_ = 0f;
                                                                        } else {
                                                                            let _e2164_ = (1f - _e1938_);
                                                                            phi_9092_ = (((_e1927_ * _e2164_) * _e2164_) * _e2164_);
                                                                        }
                                                                        let _e2169_ = phi_9092_;
                                                                        let _e2172_ = bitcast<u32>(_e2148_);
                                                                        let _e2173_ = (_e2172_ & 2139095040u);
                                                                        if (_e2173_ == 2139095040u) {
                                                                            phi_5792_ = true;
                                                                        } else {
                                                                            phi_5792_ = (_e2173_ == 0u);
                                                                        }
                                                                        let _e2177_ = phi_5792_;
                                                                        phi_5799_ = type_21_(bitcast<f32>(select(_e2172_, 0u, _e2177_)), ((_e2148_ - _e2169_) * _e2153_), ((_e2160_ - _e2148_) * _e2153_));
                                                                    }
                                                                    let _e2182_ = phi_5799_;
                                                                    phi_5800_ = _e2182_;
                                                                    phi_5801_ = _e2126_;
                                                                }
                                                                let _e2184_ = phi_5800_;
                                                                let _e2186_ = phi_5801_;
                                                                if _e2186_ {
                                                                    phi_5806_ = type_21_(0f, 0f, 0f);
                                                                } else {
                                                                    phi_5806_ = type_21_();
                                                                }
                                                                let _e2188_ = phi_5806_;
                                                                phi_5807_ = _e2188_;
                                                                phi_5808_ = _e2184_;
                                                                phi_5809_ = _e2186_;
                                                            }
                                                            let _e2223_ = phi_5807_;
                                                            let _e2225_ = phi_5808_;
                                                            let _e2227_ = phi_5809_;
                                                            phi_5813_ = _e2223_;
                                                            phi_5814_ = _e2225_;
                                                            phi_5815_ = _e2227_;
                                                        }
                                                        let _e2229_ = phi_5813_;
                                                        let _e2231_ = phi_5814_;
                                                        let _e2233_ = phi_5815_;
                                                        if _e2233_ {
                                                            phi_5819_ = _e2229_;
                                                        } else {
                                                            phi_5819_ = _e2231_;
                                                        }
                                                        let _e2235_ = phi_5819_;
                                                        phi_5825_ = (((1f - _e1225_) * _e2080_) + (_e1225_ * _e2235_.member));
                                                    } else {
                                                        phi_5825_ = _e2080_;
                                                    }
                                                    let _e2242_ = phi_5825_;
                                                    let _e2245_ = bitcast<u32>((_e2242_ + (_e1194_ * _e2078_)));
                                                    let _e2246_ = (_e2245_ & 2139095040u);
                                                    if (_e2246_ == 2139095040u) {
                                                        phi_5838_ = true;
                                                    } else {
                                                        phi_5838_ = (_e2246_ == 0u);
                                                    }
                                                    let _e2250_ = phi_5838_;
                                                    phi_5844_ = bitcast<f32>(select(_e2245_, 0u, _e2250_));
                                                } else {
                                                    phi_5844_ = 0f;
                                                }
                                                let _e2254_ = phi_5844_;
                                                if _e159_ {
                                                    if _e1844_ {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e132_] = _e2254_;
                                                    if _e1849_ {
                                                        let _e2272_ = bitcast<u32>(_e1485_);
                                                        let _e2273_ = (_e2272_ & 2139095040u);
                                                        if (_e2273_ == 2139095040u) {
                                                            phi_5868_ = true;
                                                        } else {
                                                            phi_5868_ = (_e2273_ == 0u);
                                                        }
                                                        let _e2277_ = phi_5868_;
                                                        halo[2] = bitcast<f32>(select(_e2272_, 0u, _e2277_));
                                                    }
                                                    workgroupBarrier();
                                                    if _e1849_ {
                                                        let _e2287_ = halo[2];
                                                        phi_5890_ = _e2287_;
                                                    } else {
                                                        let _e2282_ = ((_e132_ - 1u) & 255u);
                                                        if (_e2282_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2285_ = scan_scratch[_e2282_];
                                                        phi_5890_ = _e2285_;
                                                    }
                                                    let _e2289_ = phi_5890_;
                                                    if _e1552_ {
                                                        if (_e1843_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2294_ = scan_scratch[_e1843_];
                                                        phi_5904_ = _e2294_;
                                                    } else {
                                                        let _e2291_ = halo[2];
                                                        phi_5904_ = _e2291_;
                                                    }
                                                    let _e2296_ = phi_5904_;
                                                    workgroupBarrier();
                                                    if _e366_ {
                                                        let _e2303_ = bitcast<u32>((((1f - _e1256_) * (0.5f * (_e2254_ + _e2289_))) + (_e1256_ * _e1893_)));
                                                        let _e2304_ = (_e2303_ & 2139095040u);
                                                        if (_e2304_ == 2139095040u) {
                                                            phi_5924_ = true;
                                                        } else {
                                                            phi_5924_ = (_e2304_ == 0u);
                                                        }
                                                        let _e2308_ = phi_5924_;
                                                        phi_5930_ = bitcast<f32>(select(_e2303_, 0u, _e2308_));
                                                    } else {
                                                        phi_5930_ = 0f;
                                                    }
                                                    let _e2312_ = phi_5930_;
                                                    phi_5959_ = type_22_(_e2312_, _e1599_, _e1623_, _e1918_, _e1910_, _e2296_);
                                                } else {
                                                    if _e366_ {
                                                        let _e2261_ = bitcast<u32>((((1f - _e1256_) * _e2254_) + (_e1256_ * (0.5f * (_e1826_ + _e1893_)))));
                                                        let _e2262_ = (_e2261_ & 2139095040u);
                                                        if (_e2262_ == 2139095040u) {
                                                            phi_5951_ = true;
                                                        } else {
                                                            phi_5951_ = (_e2262_ == 0u);
                                                        }
                                                        let _e2266_ = phi_5951_;
                                                        phi_5957_ = bitcast<f32>(select(_e2261_, 0u, _e2266_));
                                                    } else {
                                                        phi_5957_ = 0f;
                                                    }
                                                    let _e2270_ = phi_5957_;
                                                    phi_5959_ = type_22_(_e2270_, _e1599_, _e1623_, _e1918_, _e1910_, 0f);
                                                }
                                                let _e2315_ = phi_5959_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_5976_ = vec4<f32>(_e2315_.member, _e771_.y, _e771_.z, _e771_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_5976_ = vec4<f32>(_e771_.x, _e2315_.member, _e771_.z, _e771_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_5976_ = vec4<f32>(_e771_.x, _e771_.y, _e2315_.member, _e771_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_5976_ = vec4<f32>(_e771_.x, _e771_.y, _e771_.z, _e2315_.member);
                                                        break;
                                                    }
                                                }
                                                let _e2344_ = phi_5976_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_5987_ = vec4<f32>(_e2315_.member_1_, _e767_.y, _e767_.z, _e767_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_5987_ = vec4<f32>(_e767_.x, _e2315_.member_1_, _e767_.z, _e767_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_5987_ = vec4<f32>(_e767_.x, _e767_.y, _e2315_.member_1_, _e767_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_5987_ = vec4<f32>(_e767_.x, _e767_.y, _e767_.z, _e2315_.member_1_);
                                                        break;
                                                    }
                                                }
                                                let _e2367_ = phi_5987_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_5998_ = vec4<f32>(_e2315_.member_2_, _e787_.y, _e787_.z, _e787_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_5998_ = vec4<f32>(_e787_.x, _e2315_.member_2_, _e787_.z, _e787_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_5998_ = vec4<f32>(_e787_.x, _e787_.y, _e2315_.member_2_, _e787_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_5998_ = vec4<f32>(_e787_.x, _e787_.y, _e787_.z, _e2315_.member_2_);
                                                        break;
                                                    }
                                                }
                                                let _e2390_ = phi_5998_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_6009_ = vec4<f32>(_e2315_.member_3_, _e783_.y, _e783_.z, _e783_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6009_ = vec4<f32>(_e783_.x, _e2315_.member_3_, _e783_.z, _e783_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6009_ = vec4<f32>(_e783_.x, _e783_.y, _e2315_.member_3_, _e783_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6009_ = vec4<f32>(_e783_.x, _e783_.y, _e783_.z, _e2315_.member_3_);
                                                        break;
                                                    }
                                                }
                                                let _e2413_ = phi_6009_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_6020_ = vec4<f32>(_e2315_.member_4_, _e779_.y, _e779_.z, _e779_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6020_ = vec4<f32>(_e779_.x, _e2315_.member_4_, _e779_.z, _e779_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6020_ = vec4<f32>(_e779_.x, _e779_.y, _e2315_.member_4_, _e779_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6020_ = vec4<f32>(_e779_.x, _e779_.y, _e779_.z, _e2315_.member_4_);
                                                        break;
                                                    }
                                                }
                                                let _e2436_ = phi_6020_;
                                                switch bitcast<i32>(_e791_) {
                                                    case 0: {
                                                        phi_6031_ = vec4<f32>(_e2315_.member_5_, _e775_.y, _e775_.z, _e775_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6031_ = vec4<f32>(_e775_.x, _e2315_.member_5_, _e775_.z, _e775_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6031_ = vec4<f32>(_e775_.x, _e775_.y, _e2315_.member_5_, _e775_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6031_ = vec4<f32>(_e775_.x, _e775_.y, _e775_.z, _e2315_.member_5_);
                                                        break;
                                                    }
                                                }
                                                let _e2459_ = phi_6031_;
                                                if _e157_ {
                                                    phi_9958_ = _e1535_;
                                                    phi_8163_ = _e765_;
                                                    phi_8164_ = _e769_;
                                                    phi_8165_ = _e773_;
                                                    phi_8166_ = _e777_;
                                                    phi_8167_ = _e781_;
                                                    phi_8168_ = _e785_;
                                                } else {
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_6045_ = _e761_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6045_ = _e761_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6045_ = _e761_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6045_ = _e761_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2466_ = phi_6045_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_6056_ = _e785_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6056_ = _e785_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6056_ = _e785_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6056_ = _e785_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2473_ = phi_6056_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_6067_ = _e781_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6067_ = _e781_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6067_ = _e781_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6067_ = _e781_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2480_ = phi_6067_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_6078_ = _e777_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6078_ = _e777_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6078_ = _e777_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6078_ = _e777_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2487_ = phi_6078_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_6089_ = _e773_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6089_ = _e773_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6089_ = _e773_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6089_ = _e773_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2494_ = phi_6089_;
                                                    if _e366_ {
                                                        phi_6100_ = type_20_(_e822_, (_e1486_ * ((_e853_ * _e1325_) + (_e884_ * _e1448_))));
                                                    } else {
                                                        phi_6100_ = type_20_(1f, 0f);
                                                    }
                                                    let _e2501_ = phi_6100_;
                                                    if _e1497_ {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1496_] = _e2501_.member;
                                                    if _e1500_ {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1499_] = _e2501_.member_1_;
                                                    workgroupBarrier();
                                                    phi_6119_ = 1u;
                                                    phi_6122_ = _e2501_;
                                                    loop {
                                                        let _e2505_ = phi_6119_;
                                                        let _e2507_ = phi_6122_;
                                                        local_2_ = _e2507_;
                                                        local_3_ = _e2507_;
                                                        let _e2508_ = (_e2505_ < 256u);
                                                        if _e2508_ {
                                                            if (_e1496_ >= _e2505_) {
                                                                let _e2511_ = ((_e1496_ - _e2505_) & 255u);
                                                                if (_e2511_ < 512u) {
                                                                } else {
                                                                    phi_9708_ = true;
                                                                    break;
                                                                }
                                                                let _e2514_ = scan_scratch[_e2511_];
                                                                let _e2515_ = (256u + _e2511_);
                                                                if (_e2515_ < 512u) {
                                                                } else {
                                                                    phi_9708_ = true;
                                                                    break;
                                                                }
                                                                let _e2518_ = scan_scratch[_e2515_];
                                                                phi_6160_ = type_20_((_e2507_.member * _e2514_), ((_e2507_.member * _e2518_) + _e2507_.member_1_));
                                                            } else {
                                                                phi_6160_ = _e2507_;
                                                            }
                                                            let _e2526_ = phi_6160_;
                                                            workgroupBarrier();
                                                            if _e1497_ {
                                                            } else {
                                                                phi_9708_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1496_] = _e2526_.member;
                                                            if _e1500_ {
                                                            } else {
                                                                phi_9708_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1499_] = _e2526_.member_1_;
                                                            workgroupBarrier();
                                                            phi_6120_ = (_e2505_ << bitcast<u32>(1i));
                                                            phi_6123_ = _e2526_;
                                                        } else {
                                                            phi_6120_ = u32();
                                                            phi_6123_ = type_20_();
                                                        }
                                                        let _e2532_ = phi_6120_;
                                                        let _e2534_ = phi_6123_;
                                                        phi_6119_ = _e2532_;
                                                        phi_6122_ = _e2534_;
                                                        phi_9708_ = _e1535_;
                                                        if !(_e2508_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2537_ = phi_9708_;
                                                    phi_9956_ = _e2537_;
                                                    if _e2537_ {
                                                        break;
                                                    }
                                                    let _e2539_ = local_2_;
                                                    let _e2542_ = local_3_;
                                                    let _e2546_ = bitcast<u32>(((_e2539_.member * _e2473_) + _e2542_.member_1_));
                                                    let _e2547_ = (_e2546_ & 2139095040u);
                                                    if (_e2547_ == 2139095040u) {
                                                        phi_6194_ = true;
                                                    } else {
                                                        phi_6194_ = (_e2547_ == 0u);
                                                    }
                                                    let _e2551_ = phi_6194_;
                                                    let _e2553_ = bitcast<f32>(select(_e2546_, 0u, _e2551_));
                                                    if _e1552_ {
                                                        if (_e372_ <= 256u) {
                                                            phi_6209_ = (_e372_ - 1u);
                                                        } else {
                                                            phi_6209_ = 255u;
                                                        }
                                                        let _e2557_ = phi_6209_;
                                                        if (_e2557_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2560_ = scan_scratch[_e2557_];
                                                        let _e2561_ = (256u + _e2557_);
                                                        if (_e2561_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2564_ = scan_scratch[_e2561_];
                                                        let _e2567_ = bitcast<u32>(((_e2560_ * _e2473_) + _e2564_));
                                                        let _e2568_ = (_e2567_ & 2139095040u);
                                                        if (_e2568_ == 2139095040u) {
                                                            phi_6237_ = true;
                                                        } else {
                                                            phi_6237_ = (_e2568_ == 0u);
                                                        }
                                                        let _e2572_ = phi_6237_;
                                                        phi_6243_ = bitcast<f32>(select(_e2567_, 0u, _e2572_));
                                                    } else {
                                                        phi_6243_ = _e2473_;
                                                    }
                                                    let _e2576_ = phi_6243_;
                                                    workgroupBarrier();
                                                    let _e2577_ = bitcast<u32>(_e2553_);
                                                    let _e2578_ = (_e2577_ & 2139095040u);
                                                    let _e2579_ = (_e2578_ == 2139095040u);
                                                    if _e2579_ {
                                                        if ((_e2577_ & 2147483647u) > 2139095040u) {
                                                            phi_6310_ = 0f;
                                                        } else {
                                                            if ((_e2577_ & 2147483648u) == 0u) {
                                                                phi_6309_ = 1000000000f;
                                                            } else {
                                                                phi_6309_ = -1000000000f;
                                                            }
                                                            let _e2596_ = phi_6309_;
                                                            phi_6310_ = _e2596_;
                                                        }
                                                        let _e2598_ = phi_6310_;
                                                        phi_6369_ = _e2598_;
                                                    } else {
                                                        if (_e2553_ < -1000000000f) {
                                                            phi_6368_ = -1000000000f;
                                                        } else {
                                                            if (_e2553_ > 1000000000f) {
                                                                phi_6367_ = 1000000000f;
                                                            } else {
                                                                if _e2579_ {
                                                                    phi_6361_ = true;
                                                                } else {
                                                                    phi_6361_ = (_e2578_ == 0u);
                                                                }
                                                                let _e2584_ = phi_6361_;
                                                                phi_6367_ = bitcast<f32>(select(_e2577_, 0u, _e2584_));
                                                            }
                                                            let _e2588_ = phi_6367_;
                                                            phi_6368_ = _e2588_;
                                                        }
                                                        let _e2590_ = phi_6368_;
                                                        phi_6369_ = _e2590_;
                                                    }
                                                    let _e2600_ = phi_6369_;
                                                    let _e2601_ = bitcast<u32>(_e2576_);
                                                    let _e2602_ = (_e2601_ & 2139095040u);
                                                    let _e2603_ = (_e2602_ == 2139095040u);
                                                    if _e2603_ {
                                                        if ((_e2601_ & 2147483647u) > 2139095040u) {
                                                            phi_6436_ = 0f;
                                                        } else {
                                                            if ((_e2601_ & 2147483648u) == 0u) {
                                                                phi_6435_ = 1000000000f;
                                                            } else {
                                                                phi_6435_ = -1000000000f;
                                                            }
                                                            let _e2620_ = phi_6435_;
                                                            phi_6436_ = _e2620_;
                                                        }
                                                        let _e2622_ = phi_6436_;
                                                        phi_6495_ = _e2622_;
                                                    } else {
                                                        if (_e2576_ < -1000000000f) {
                                                            phi_6494_ = -1000000000f;
                                                        } else {
                                                            if (_e2576_ > 1000000000f) {
                                                                phi_6493_ = 1000000000f;
                                                            } else {
                                                                if _e2603_ {
                                                                    phi_6487_ = true;
                                                                } else {
                                                                    phi_6487_ = (_e2602_ == 0u);
                                                                }
                                                                let _e2608_ = phi_6487_;
                                                                phi_6493_ = bitcast<f32>(select(_e2601_, 0u, _e2608_));
                                                            }
                                                            let _e2612_ = phi_6493_;
                                                            phi_6494_ = _e2612_;
                                                        }
                                                        let _e2614_ = phi_6494_;
                                                        phi_6495_ = _e2614_;
                                                    }
                                                    let _e2624_ = phi_6495_;
                                                    if _e366_ {
                                                        let _e2625_ = bitcast<u32>(_e2466_);
                                                        let _e2626_ = (_e2625_ & 2139095040u);
                                                        let _e2627_ = (_e2626_ == 2139095040u);
                                                        if _e2627_ {
                                                            if ((_e2625_ & 2147483647u) > 2139095040u) {
                                                                phi_6565_ = 0f;
                                                            } else {
                                                                if ((_e2625_ & 2147483648u) == 0u) {
                                                                    phi_6564_ = 64f;
                                                                } else {
                                                                    phi_6564_ = -64f;
                                                                }
                                                                let _e2644_ = phi_6564_;
                                                                phi_6565_ = _e2644_;
                                                            }
                                                            let _e2646_ = phi_6565_;
                                                            phi_6624_ = _e2646_;
                                                        } else {
                                                            if (_e2466_ < -64f) {
                                                                phi_6623_ = -64f;
                                                            } else {
                                                                if (_e2466_ > 64f) {
                                                                    phi_6622_ = 64f;
                                                                } else {
                                                                    if _e2627_ {
                                                                        phi_6616_ = true;
                                                                    } else {
                                                                        phi_6616_ = (_e2626_ == 0u);
                                                                    }
                                                                    let _e2632_ = phi_6616_;
                                                                    phi_6622_ = bitcast<f32>(select(_e2625_, 0u, _e2632_));
                                                                }
                                                                let _e2636_ = phi_6622_;
                                                                phi_6623_ = _e2636_;
                                                            }
                                                            let _e2638_ = phi_6623_;
                                                            phi_6624_ = _e2638_;
                                                        }
                                                        let _e2648_ = phi_6624_;
                                                        let _e2649_ = bitcast<u32>(_e2600_);
                                                        let _e2650_ = (_e2649_ & 2139095040u);
                                                        let _e2651_ = (_e2650_ == 2139095040u);
                                                        if _e2651_ {
                                                            if ((_e2649_ & 2147483647u) > 2139095040u) {
                                                                phi_6690_ = 0f;
                                                            } else {
                                                                if ((_e2649_ & 2147483648u) == 0u) {
                                                                    phi_6689_ = 1000000000f;
                                                                } else {
                                                                    phi_6689_ = 0f;
                                                                }
                                                                let _e2668_ = phi_6689_;
                                                                phi_6690_ = _e2668_;
                                                            }
                                                            let _e2670_ = phi_6690_;
                                                            phi_6749_ = _e2670_;
                                                        } else {
                                                            if (_e2600_ < 0f) {
                                                                phi_6748_ = 0f;
                                                            } else {
                                                                if (_e2600_ > 1000000000f) {
                                                                    phi_6747_ = 1000000000f;
                                                                } else {
                                                                    if _e2651_ {
                                                                        phi_6741_ = true;
                                                                    } else {
                                                                        phi_6741_ = (_e2650_ == 0u);
                                                                    }
                                                                    let _e2656_ = phi_6741_;
                                                                    phi_6747_ = bitcast<f32>(select(_e2649_, 0u, _e2656_));
                                                                }
                                                                let _e2660_ = phi_6747_;
                                                                phi_6748_ = _e2660_;
                                                            }
                                                            let _e2662_ = phi_6748_;
                                                            phi_6749_ = _e2662_;
                                                        }
                                                        let _e2672_ = phi_6749_;
                                                        let _e2673_ = (_e2672_ - _e946_);
                                                        let _e2676_ = (select(0f, _e2673_, (_e2673_ > 0f)) + _e977_);
                                                        let _e2677_ = bitcast<u32>(_e2676_);
                                                        if ((_e2677_ & 2147483647u) > 2139095040u) {
                                                            phi_6810_ = f32();
                                                            phi_6811_ = true;
                                                        } else {
                                                            let _e2680_ = (_e2676_ <= 0f);
                                                            if _e2680_ {
                                                                phi_6809_ = f32();
                                                            } else {
                                                                let _e2681_ = (_e2677_ & 2139095040u);
                                                                if (_e2681_ != 2139095040u) {
                                                                    let _e2683_ = (_e2681_ == 0u);
                                                                    if _e2683_ {
                                                                        phi_6787_ = bitcast<u32>((_e2676_ * 16777216f));
                                                                    } else {
                                                                        phi_6787_ = _e2677_;
                                                                    }
                                                                    let _e2687_ = phi_6787_;
                                                                    let _e2697_ = bitcast<f32>(((_e2687_ & 8388607u) | 1065353216u));
                                                                    let _e2698_ = (_e2697_ - 1f);
                                                                    phi_6808_ = ((f32(((bitcast<i32>(((_e2687_ >> bitcast<u32>(23u)) & 255u)) - 127i) + select(0i, -24i, _e2683_))) + _e2698_) + ((_e2698_ * (2f - _e2697_)) * (0.4407808f + (_e2698_ * (-0.24266946f + (_e2698_ * 0.08161574f))))));
                                                                } else {
                                                                    phi_6808_ = 128f;
                                                                }
                                                                let _e2710_ = phi_6808_;
                                                                phi_6809_ = _e2710_;
                                                            }
                                                            let _e2712_ = phi_6809_;
                                                            phi_6810_ = _e2712_;
                                                            phi_6811_ = _e2680_;
                                                        }
                                                        let _e2714_ = phi_6810_;
                                                        let _e2716_ = phi_6811_;
                                                        let _e2718_ = (select(_e2714_, -126f, _e2716_) - _e1008_);
                                                        let _e2722_ = (_e1070_ - (_e1039_ * select(0f, _e2718_, (_e2718_ > 0f))));
                                                        let _e2723_ = bitcast<u32>(_e2722_);
                                                        let _e2724_ = (_e2723_ & 2139095040u);
                                                        let _e2725_ = (_e2724_ == 2139095040u);
                                                        if _e2725_ {
                                                            if ((_e2723_ & 2147483647u) > 2139095040u) {
                                                                phi_6889_ = 0f;
                                                            } else {
                                                                if ((_e2723_ & 2147483648u) == 0u) {
                                                                    phi_6888_ = 4f;
                                                                } else {
                                                                    phi_6888_ = -5f;
                                                                }
                                                                let _e2742_ = phi_6888_;
                                                                phi_6889_ = _e2742_;
                                                            }
                                                            let _e2744_ = phi_6889_;
                                                            phi_6948_ = _e2744_;
                                                        } else {
                                                            if (_e2722_ < -5f) {
                                                                phi_6947_ = -5f;
                                                            } else {
                                                                if (_e2722_ > 4f) {
                                                                    phi_6946_ = 4f;
                                                                } else {
                                                                    if _e2725_ {
                                                                        phi_6940_ = true;
                                                                    } else {
                                                                        phi_6940_ = (_e2724_ == 0u);
                                                                    }
                                                                    let _e2730_ = phi_6940_;
                                                                    phi_6946_ = bitcast<f32>(select(_e2723_, 0u, _e2730_));
                                                                }
                                                                let _e2734_ = phi_6946_;
                                                                phi_6947_ = _e2734_;
                                                            }
                                                            let _e2736_ = phi_6947_;
                                                            phi_6948_ = _e2736_;
                                                        }
                                                        let _e2746_ = phi_6948_;
                                                        let _e2748_ = select(-5f, _e2746_, (_e2746_ >= -5f));
                                                        let _e2750_ = select(5f, _e2748_, (_e2748_ <= 5f));
                                                        let _e2752_ = bitcast<u32>((_e2750_ + 12582912f));
                                                        let _e2756_ = (_e2750_ - f32((bitcast<i32>(_e2752_) - 1262485504i)));
                                                        let _e2777_ = ((((bitcast<f32>(((_e2752_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e2756_)) * _e2756_)) * _e2756_)) * _e2756_)) * _e2756_))) * (1f + (_e1101_ * _e2648_))) * _e1325_) + (_e1132_ * _e2600_));
                                                        let _e2778_ = bitcast<u32>(_e2777_);
                                                        let _e2779_ = (_e2778_ & 2139095040u);
                                                        let _e2780_ = (_e2779_ == 2139095040u);
                                                        if _e2780_ {
                                                            if ((_e2778_ & 2147483647u) > 2139095040u) {
                                                                phi_7051_ = 0f;
                                                            } else {
                                                                if ((_e2778_ & 2147483648u) == 0u) {
                                                                    phi_7050_ = 1000000000f;
                                                                } else {
                                                                    phi_7050_ = -1000000000f;
                                                                }
                                                                let _e2797_ = phi_7050_;
                                                                phi_7051_ = _e2797_;
                                                            }
                                                            let _e2799_ = phi_7051_;
                                                            phi_7110_ = _e2799_;
                                                        } else {
                                                            if (_e2777_ < -1000000000f) {
                                                                phi_7109_ = -1000000000f;
                                                            } else {
                                                                if (_e2777_ > 1000000000f) {
                                                                    phi_7108_ = 1000000000f;
                                                                } else {
                                                                    if _e2780_ {
                                                                        phi_7102_ = true;
                                                                    } else {
                                                                        phi_7102_ = (_e2779_ == 0u);
                                                                    }
                                                                    let _e2785_ = phi_7102_;
                                                                    phi_7108_ = bitcast<f32>(select(_e2778_, 0u, _e2785_));
                                                                }
                                                                let _e2789_ = phi_7108_;
                                                                phi_7109_ = _e2789_;
                                                            }
                                                            let _e2791_ = phi_7109_;
                                                            phi_7110_ = _e2791_;
                                                        }
                                                        let _e2801_ = phi_7110_;
                                                        phi_7111_ = _e2801_;
                                                    } else {
                                                        phi_7111_ = 0f;
                                                    }
                                                    let _e2803_ = phi_7111_;
                                                    let _e2804_ = bitcast<u32>(_e2803_);
                                                    let _e2805_ = (_e2804_ & 2139095040u);
                                                    let _e2806_ = (_e2805_ == 2139095040u);
                                                    if _e2806_ {
                                                        if ((_e2804_ & 2147483647u) > 2139095040u) {
                                                            phi_7178_ = 0f;
                                                        } else {
                                                            if ((_e2804_ & 2147483648u) == 0u) {
                                                                phi_7177_ = 1000000f;
                                                            } else {
                                                                phi_7177_ = -1000000f;
                                                            }
                                                            let _e2823_ = phi_7177_;
                                                            phi_7178_ = _e2823_;
                                                        }
                                                        let _e2825_ = phi_7178_;
                                                        phi_7237_ = _e2825_;
                                                    } else {
                                                        if (_e2803_ < -1000000f) {
                                                            phi_7236_ = -1000000f;
                                                        } else {
                                                            if (_e2803_ > 1000000f) {
                                                                phi_7235_ = 1000000f;
                                                            } else {
                                                                if _e2806_ {
                                                                    phi_7229_ = true;
                                                                } else {
                                                                    phi_7229_ = (_e2805_ == 0u);
                                                                }
                                                                let _e2811_ = phi_7229_;
                                                                phi_7235_ = bitcast<f32>(select(_e2804_, 0u, _e2811_));
                                                            }
                                                            let _e2815_ = phi_7235_;
                                                            phi_7236_ = _e2815_;
                                                        }
                                                        let _e2817_ = phi_7236_;
                                                        phi_7237_ = _e2817_;
                                                    }
                                                    let _e2827_ = phi_7237_;
                                                    let _e2828_ = (_e2827_ * _e1163_);
                                                    let _e2833_ = select(0f, _e2828_, (bitcast<f32>((bitcast<u32>(_e2828_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e2835_ = select(_e2833_, -4096f, (_e2833_ < -4096f));
                                                    let _e2837_ = select(_e2835_, 4096f, (_e2835_ > 4096f));
                                                    if _e1837_ {
                                                        phi_7273_ = 0u;
                                                    } else {
                                                        if (_e372_ <= 256u) {
                                                            phi_7272_ = (_e372_ - 1u);
                                                        } else {
                                                            phi_7272_ = 255u;
                                                        }
                                                        let _e2841_ = phi_7272_;
                                                        phi_7273_ = _e2841_;
                                                    }
                                                    let _e2843_ = phi_7273_;
                                                    if _e1844_ {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e132_] = _e2827_;
                                                    if _e1847_ {
                                                    } else {
                                                        phi_9956_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1846_] = _e2837_;
                                                    if _e1849_ {
                                                        let _e2844_ = bitcast<u32>(_e2487_);
                                                        let _e2845_ = (_e2844_ & 2139095040u);
                                                        let _e2846_ = (_e2845_ == 2139095040u);
                                                        if _e2846_ {
                                                            if ((_e2844_ & 2147483647u) > 2139095040u) {
                                                                phi_7357_ = 0f;
                                                            } else {
                                                                if ((_e2844_ & 2147483648u) == 0u) {
                                                                    phi_7356_ = 1000000f;
                                                                } else {
                                                                    phi_7356_ = -1000000f;
                                                                }
                                                                let _e2863_ = phi_7356_;
                                                                phi_7357_ = _e2863_;
                                                            }
                                                            let _e2865_ = phi_7357_;
                                                            phi_7416_ = _e2865_;
                                                        } else {
                                                            if (_e2487_ < -1000000f) {
                                                                phi_7415_ = -1000000f;
                                                            } else {
                                                                if (_e2487_ > 1000000f) {
                                                                    phi_7414_ = 1000000f;
                                                                } else {
                                                                    if _e2846_ {
                                                                        phi_7408_ = true;
                                                                    } else {
                                                                        phi_7408_ = (_e2845_ == 0u);
                                                                    }
                                                                    let _e2851_ = phi_7408_;
                                                                    phi_7414_ = bitcast<f32>(select(_e2844_, 0u, _e2851_));
                                                                }
                                                                let _e2855_ = phi_7414_;
                                                                phi_7415_ = _e2855_;
                                                            }
                                                            let _e2857_ = phi_7415_;
                                                            phi_7416_ = _e2857_;
                                                        }
                                                        let _e2867_ = phi_7416_;
                                                        halo[0] = _e2867_;
                                                        let _e2873_ = select(0f, _e2480_, (bitcast<f32>((bitcast<u32>(_e2480_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e2875_ = select(_e2873_, -4096f, (_e2873_ < -4096f));
                                                        halo[1] = select(_e2875_, 4096f, (_e2875_ > 4096f));
                                                    }
                                                    workgroupBarrier();
                                                    if _e1849_ {
                                                        let _e2885_ = halo[0];
                                                        phi_7458_ = _e2885_;
                                                    } else {
                                                        let _e2880_ = ((_e132_ - 1u) & 255u);
                                                        if (_e2880_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2883_ = scan_scratch[_e2880_];
                                                        phi_7458_ = _e2883_;
                                                    }
                                                    let _e2887_ = phi_7458_;
                                                    if _e1849_ {
                                                        let _e2895_ = halo[1];
                                                        phi_7475_ = _e2895_;
                                                    } else {
                                                        let _e2890_ = (256u + ((_e132_ - 1u) & 255u));
                                                        if (_e2890_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2893_ = scan_scratch[_e2890_];
                                                        phi_7475_ = _e2893_;
                                                    }
                                                    let _e2897_ = phi_7475_;
                                                    if _e1552_ {
                                                        if (_e2843_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2902_ = scan_scratch[_e2843_];
                                                        phi_7489_ = _e2902_;
                                                    } else {
                                                        let _e2899_ = halo[0];
                                                        phi_7489_ = _e2899_;
                                                    }
                                                    let _e2904_ = phi_7489_;
                                                    if _e1552_ {
                                                        let _e2907_ = (256u + _e2843_);
                                                        if (_e2907_ < 512u) {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        let _e2910_ = scan_scratch[_e2907_];
                                                        phi_7504_ = _e2910_;
                                                    } else {
                                                        let _e2906_ = halo[1];
                                                        phi_7504_ = _e2906_;
                                                    }
                                                    let _e2912_ = phi_7504_;
                                                    workgroupBarrier();
                                                    if _e366_ {
                                                        let _e2917_ = select(0f, _e2897_, (bitcast<f32>((bitcast<u32>(_e2897_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e2919_ = select(_e2917_, -4096f, (_e2917_ < -4096f));
                                                        let _e2921_ = select(_e2919_, 4096f, (_e2919_ > 4096f));
                                                        let _e2926_ = select(0f, _e2837_, (bitcast<f32>((bitcast<u32>(_e2837_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e2928_ = select(_e2926_, -4096f, (_e2926_ < -4096f));
                                                        let _e2930_ = select(_e2928_, 4096f, (_e2928_ > 4096f));
                                                        let _e2931_ = (_e2930_ * _e2930_);
                                                        let _e2932_ = (_e2921_ * _e2921_);
                                                        let _e2933_ = (1f + _e2931_);
                                                        let _e2934_ = (1f + _e2932_);
                                                        if (_e2933_ != _e2933_) {
                                                            phi_9103_ = true;
                                                        } else {
                                                            phi_9103_ = (0.000000000001f >= _e2933_);
                                                        }
                                                        let _e2938_ = phi_9103_;
                                                        let _e2939_ = select(_e2933_, 0.000000000001f, _e2938_);
                                                        let _e2940_ = (0.5f * _e2939_);
                                                        let _e2945_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2939_) >> bitcast<u32>(1i))));
                                                        let _e2949_ = (_e2945_ * (1.5f - (_e2940_ * (_e2945_ * _e2945_))));
                                                        let _e2953_ = (_e2949_ * (1.5f - (_e2940_ * (_e2949_ * _e2949_))));
                                                        let _e2957_ = (_e2953_ * (1.5f - (_e2940_ * (_e2953_ * _e2953_))));
                                                        if (_e2934_ != _e2934_) {
                                                            phi_9118_ = true;
                                                        } else {
                                                            phi_9118_ = (0.000000000001f >= _e2934_);
                                                        }
                                                        let _e2961_ = phi_9118_;
                                                        let _e2962_ = select(_e2934_, 0.000000000001f, _e2961_);
                                                        let _e2963_ = (0.5f * _e2962_);
                                                        let _e2968_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2962_) >> bitcast<u32>(1i))));
                                                        let _e2972_ = (_e2968_ * (1.5f - (_e2963_ * (_e2968_ * _e2968_))));
                                                        let _e2976_ = (_e2972_ * (1.5f - (_e2963_ * (_e2972_ * _e2972_))));
                                                        let _e2980_ = (_e2976_ * (1.5f - (_e2963_ * (_e2976_ * _e2976_))));
                                                        let _e2981_ = (_e2933_ * _e2957_);
                                                        let _e2982_ = (_e2934_ * _e2980_);
                                                        let _e2983_ = (_e2981_ + 1f);
                                                        let _e2986_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2983_)));
                                                        let _e2990_ = (_e2986_ + (_e2986_ * (1f - (_e2983_ * _e2986_))));
                                                        let _e2994_ = (_e2990_ + (_e2990_ * (1f - (_e2983_ * _e2990_))));
                                                        let _e2999_ = (_e2931_ * (_e2994_ + (_e2994_ * (1f - (_e2983_ * _e2994_)))));
                                                        let _e3000_ = (_e2982_ + 1f);
                                                        let _e3003_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3000_)));
                                                        let _e3007_ = (_e3003_ + (_e3003_ * (1f - (_e3000_ * _e3003_))));
                                                        let _e3011_ = (_e3007_ + (_e3007_ * (1f - (_e3000_ * _e3007_))));
                                                        let _e3016_ = (_e2932_ * (_e3011_ + (_e3011_ * (1f - (_e3000_ * _e3011_)))));
                                                        let _e3017_ = (_e2981_ + _e2982_);
                                                        let _e3020_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3017_)));
                                                        let _e3024_ = (_e3020_ + (_e3020_ * (1f - (_e3017_ * _e3020_))));
                                                        let _e3028_ = (_e3024_ + (_e3024_ * (1f - (_e3017_ * _e3024_))));
                                                        let _e3032_ = (_e3028_ + (_e3028_ * (1f - (_e3017_ * _e3028_))));
                                                        let _e3038_ = (((_e2930_ + _e2921_) * _e3032_) * (1f + (0.5f * (_e2957_ * _e2980_))));
                                                        let _e3039_ = (_e2999_ + _e3016_);
                                                        let _e3050_ = ((((((_e3039_ * (2f + _e3039_)) + ((_e2999_ * _e3016_) * (1f + _e3039_))) + (_e2930_ * _e2921_)) * _e3032_) * _e2957_) * _e2980_);
                                                        let _e3053_ = bitcast<f32>((bitcast<u32>(_e2921_) & 2147483647u));
                                                        let _e3056_ = bitcast<f32>((bitcast<u32>(_e2930_) & 2147483647u));
                                                        let _e3057_ = (_e3053_ != _e3053_);
                                                        if _e3057_ {
                                                            phi_9133_ = true;
                                                        } else {
                                                            phi_9133_ = (_e3056_ >= _e3053_);
                                                        }
                                                        let _e3060_ = phi_9133_;
                                                        if (select(_e3053_, _e3056_, _e3060_) <= 0f) {
                                                            phi_7710_ = 0f;
                                                            phi_7711_ = 0f;
                                                        } else {
                                                            let _e3064_ = select(_e3038_, -1f, (_e3038_ < -1f));
                                                            let _e3068_ = select(_e3050_, 0f, (_e3050_ < 0f));
                                                            phi_7710_ = select(_e3068_, 1f, (_e3068_ > 1f));
                                                            phi_7711_ = select(_e3064_, 1f, (_e3064_ > 1f));
                                                        }
                                                        let _e3072_ = phi_7710_;
                                                        let _e3074_ = phi_7711_;
                                                        if (_e1225_ > 0f) {
                                                            if _e3057_ {
                                                                phi_9148_ = true;
                                                            } else {
                                                                phi_9148_ = (_e3056_ >= _e3053_);
                                                            }
                                                            let _e3078_ = phi_9148_;
                                                            let _e3079_ = select(_e3053_, _e3056_, _e3078_);
                                                            if (_e3079_ <= 0f) {
                                                                phi_7944_ = type_21_(0f, 0f, 0f);
                                                                phi_7945_ = type_21_();
                                                                phi_7946_ = true;
                                                            } else {
                                                                let _e3081_ = (_e2921_ != _e2921_);
                                                                if _e3081_ {
                                                                    phi_9163_ = true;
                                                                } else {
                                                                    phi_9163_ = (_e2930_ <= _e2921_);
                                                                }
                                                                let _e3084_ = phi_9163_;
                                                                let _e3085_ = select(_e2921_, _e2930_, _e3084_);
                                                                if _e3081_ {
                                                                    phi_9178_ = true;
                                                                } else {
                                                                    phi_9178_ = (_e2930_ >= _e2921_);
                                                                }
                                                                let _e3088_ = phi_9178_;
                                                                let _e3089_ = select(_e2921_, _e2930_, _e3088_);
                                                                let _e3091_ = select(_e3085_, -1f, (_e3085_ < -1f));
                                                                let _e3093_ = select(_e3091_, 1f, (_e3091_ > 1f));
                                                                let _e3095_ = select(_e3089_, -1f, (_e3089_ < -1f));
                                                                let _e3097_ = select(_e3095_, 1f, (_e3095_ > 1f));
                                                                let _e3098_ = (_e3097_ - _e3093_);
                                                                if (_e3098_ != _e3098_) {
                                                                    phi_9193_ = true;
                                                                } else {
                                                                    phi_9193_ = (0f >= _e3098_);
                                                                }
                                                                let _e3102_ = phi_9193_;
                                                                let _e3103_ = select(_e3098_, 0f, _e3102_);
                                                                let _e3104_ = (_e3097_ + _e3093_);
                                                                let _e3105_ = (0.5f * _e3104_);
                                                                let _e3106_ = (0.5f * _e3098_);
                                                                let _e3107_ = (_e3105_ * _e3105_);
                                                                let _e3108_ = (_e3106_ * _e3106_);
                                                                let _e3110_ = (1f - (_e3107_ + _e3108_));
                                                                let _e3114_ = ((_e3110_ * _e3110_) + ((4f * _e3107_) * _e3108_));
                                                                let _e3115_ = (_e3105_ * _e3110_);
                                                                let _e3116_ = (_e3115_ * _e3114_);
                                                                if (_e3079_ <= 1f) {
                                                                    let _e3188_ = (2f * _e3107_);
                                                                    let _e3194_ = (((_e3110_ - _e3188_) * _e3114_) + (_e3115_ * ((_e3104_ * 2f) * ((2f * _e3108_) - _e3110_))));
                                                                    let _e3202_ = (select(-1f, 1f, (_e2930_ >= _e2921_)) * (_e3105_ * (((_e3098_ * -1f) * _e3114_) + (_e3110_ * ((_e3098_ * 2f) * (_e3188_ - _e3110_))))));
                                                                    let _e3207_ = bitcast<u32>(_e3116_);
                                                                    let _e3208_ = (_e3207_ & 2139095040u);
                                                                    if (_e3208_ == 2139095040u) {
                                                                        phi_7866_ = true;
                                                                    } else {
                                                                        phi_7866_ = (_e3208_ == 0u);
                                                                    }
                                                                    let _e3212_ = phi_7866_;
                                                                    phi_7938_ = type_21_(bitcast<f32>(select(_e3207_, 0u, _e3212_)), (0.5f * (_e3194_ - _e3202_)), (0.5f * (_e3194_ + _e3202_)));
                                                                    phi_7939_ = type_21_();
                                                                    phi_7940_ = true;
                                                                } else {
                                                                    let _e3118_ = (_e3089_ - _e3085_);
                                                                    if (_e3103_ <= 0f) {
                                                                        phi_7931_ = type_21_();
                                                                        phi_7932_ = true;
                                                                    } else {
                                                                        let _e3120_ = (_e3118_ <= 0.000001f);
                                                                        if _e3120_ {
                                                                            phi_7930_ = type_21_();
                                                                        } else {
                                                                            if (_e3118_ != _e3118_) {
                                                                                phi_9208_ = true;
                                                                            } else {
                                                                                phi_9208_ = (0.000001f >= _e3118_);
                                                                            }
                                                                            let _e3124_ = phi_9208_;
                                                                            let _e3125_ = select(_e3118_, 0.000001f, _e3124_);
                                                                            let _e3128_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3125_)));
                                                                            let _e3132_ = (_e3128_ + (_e3128_ * (1f - (_e3125_ * _e3128_))));
                                                                            let _e3136_ = (_e3132_ + (_e3132_ * (1f - (_e3125_ * _e3132_))));
                                                                            let _e3140_ = (_e3136_ + (_e3136_ * (1f - (_e3125_ * _e3136_))));
                                                                            let _e3142_ = (_e3116_ * (_e3103_ * _e3140_));
                                                                            if ((_e2930_ - _e2921_) >= 0f) {
                                                                                phi_7906_ = _e3140_;
                                                                            } else {
                                                                                phi_7906_ = -(_e3140_);
                                                                            }
                                                                            let _e3147_ = phi_7906_;
                                                                            if (_e3056_ >= 1f) {
                                                                                phi_9227_ = 0f;
                                                                            } else {
                                                                                let _e3149_ = (1f - _e2931_);
                                                                                phi_9227_ = (((_e2930_ * _e3149_) * _e3149_) * _e3149_);
                                                                            }
                                                                            let _e3154_ = phi_9227_;
                                                                            if (_e3053_ >= 1f) {
                                                                                phi_9242_ = 0f;
                                                                            } else {
                                                                                let _e3158_ = (1f - _e2932_);
                                                                                phi_9242_ = (((_e2921_ * _e3158_) * _e3158_) * _e3158_);
                                                                            }
                                                                            let _e3163_ = phi_9242_;
                                                                            let _e3166_ = bitcast<u32>(_e3142_);
                                                                            let _e3167_ = (_e3166_ & 2139095040u);
                                                                            if (_e3167_ == 2139095040u) {
                                                                                phi_7923_ = true;
                                                                            } else {
                                                                                phi_7923_ = (_e3167_ == 0u);
                                                                            }
                                                                            let _e3171_ = phi_7923_;
                                                                            phi_7930_ = type_21_(bitcast<f32>(select(_e3166_, 0u, _e3171_)), ((_e3142_ - _e3163_) * _e3147_), ((_e3154_ - _e3142_) * _e3147_));
                                                                        }
                                                                        let _e3176_ = phi_7930_;
                                                                        phi_7931_ = _e3176_;
                                                                        phi_7932_ = _e3120_;
                                                                    }
                                                                    let _e3178_ = phi_7931_;
                                                                    let _e3180_ = phi_7932_;
                                                                    if _e3180_ {
                                                                        phi_7937_ = type_21_(0f, 0f, 0f);
                                                                    } else {
                                                                        phi_7937_ = type_21_();
                                                                    }
                                                                    let _e3182_ = phi_7937_;
                                                                    phi_7938_ = _e3182_;
                                                                    phi_7939_ = _e3178_;
                                                                    phi_7940_ = _e3180_;
                                                                }
                                                                let _e3217_ = phi_7938_;
                                                                let _e3219_ = phi_7939_;
                                                                let _e3221_ = phi_7940_;
                                                                phi_7944_ = _e3217_;
                                                                phi_7945_ = _e3219_;
                                                                phi_7946_ = _e3221_;
                                                            }
                                                            let _e3223_ = phi_7944_;
                                                            let _e3225_ = phi_7945_;
                                                            let _e3227_ = phi_7946_;
                                                            if _e3227_ {
                                                                phi_7950_ = _e3223_;
                                                            } else {
                                                                phi_7950_ = _e3225_;
                                                            }
                                                            let _e3229_ = phi_7950_;
                                                            phi_7956_ = (((1f - _e1225_) * _e3074_) + (_e1225_ * _e3229_.member));
                                                        } else {
                                                            phi_7956_ = _e3074_;
                                                        }
                                                        let _e3236_ = phi_7956_;
                                                        let _e3239_ = bitcast<u32>((_e3236_ + (_e1194_ * _e3072_)));
                                                        let _e3240_ = (_e3239_ & 2139095040u);
                                                        if (_e3240_ == 2139095040u) {
                                                            phi_7969_ = true;
                                                        } else {
                                                            phi_7969_ = (_e3240_ == 0u);
                                                        }
                                                        let _e3244_ = phi_7969_;
                                                        phi_7975_ = bitcast<f32>(select(_e3239_, 0u, _e3244_));
                                                    } else {
                                                        phi_7975_ = 0f;
                                                    }
                                                    let _e3248_ = phi_7975_;
                                                    if _e159_ {
                                                        if _e1844_ {
                                                        } else {
                                                            phi_9956_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e132_] = _e3248_;
                                                        if _e1849_ {
                                                            let _e3266_ = bitcast<u32>(_e2494_);
                                                            let _e3267_ = (_e3266_ & 2139095040u);
                                                            if (_e3267_ == 2139095040u) {
                                                                phi_7999_ = true;
                                                            } else {
                                                                phi_7999_ = (_e3267_ == 0u);
                                                            }
                                                            let _e3271_ = phi_7999_;
                                                            halo[2] = bitcast<f32>(select(_e3266_, 0u, _e3271_));
                                                        }
                                                        workgroupBarrier();
                                                        if _e1849_ {
                                                            let _e3281_ = halo[2];
                                                            phi_8021_ = _e3281_;
                                                        } else {
                                                            let _e3276_ = ((_e132_ - 1u) & 255u);
                                                            if (_e3276_ < 512u) {
                                                            } else {
                                                                phi_9956_ = true;
                                                                break;
                                                            }
                                                            let _e3279_ = scan_scratch[_e3276_];
                                                            phi_8021_ = _e3279_;
                                                        }
                                                        let _e3283_ = phi_8021_;
                                                        if _e1552_ {
                                                            if (_e2843_ < 512u) {
                                                            } else {
                                                                phi_9956_ = true;
                                                                break;
                                                            }
                                                            let _e3288_ = scan_scratch[_e2843_];
                                                            phi_8035_ = _e3288_;
                                                        } else {
                                                            let _e3285_ = halo[2];
                                                            phi_8035_ = _e3285_;
                                                        }
                                                        let _e3290_ = phi_8035_;
                                                        workgroupBarrier();
                                                        if _e366_ {
                                                            let _e3297_ = bitcast<u32>((((1f - _e1256_) * (0.5f * (_e3248_ + _e3283_))) + (_e1256_ * _e2887_)));
                                                            let _e3298_ = (_e3297_ & 2139095040u);
                                                            if (_e3298_ == 2139095040u) {
                                                                phi_8055_ = true;
                                                            } else {
                                                                phi_8055_ = (_e3298_ == 0u);
                                                            }
                                                            let _e3302_ = phi_8055_;
                                                            phi_8061_ = bitcast<f32>(select(_e3297_, 0u, _e3302_));
                                                        } else {
                                                            phi_8061_ = 0f;
                                                        }
                                                        let _e3306_ = phi_8061_;
                                                        phi_8090_ = type_22_(_e3306_, _e2600_, _e2624_, _e2912_, _e2904_, _e3290_);
                                                    } else {
                                                        if _e366_ {
                                                            let _e3255_ = bitcast<u32>((((1f - _e1256_) * _e3248_) + (_e1256_ * (0.5f * (_e2827_ + _e2887_)))));
                                                            let _e3256_ = (_e3255_ & 2139095040u);
                                                            if (_e3256_ == 2139095040u) {
                                                                phi_8082_ = true;
                                                            } else {
                                                                phi_8082_ = (_e3256_ == 0u);
                                                            }
                                                            let _e3260_ = phi_8082_;
                                                            phi_8088_ = bitcast<f32>(select(_e3255_, 0u, _e3260_));
                                                        } else {
                                                            phi_8088_ = 0f;
                                                        }
                                                        let _e3264_ = phi_8088_;
                                                        phi_8090_ = type_22_(_e3264_, _e2600_, _e2624_, _e2912_, _e2904_, 0f);
                                                    }
                                                    let _e3309_ = phi_8090_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_8107_ = vec4<f32>(_e3309_.member, _e769_.y, _e769_.z, _e769_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8107_ = vec4<f32>(_e769_.x, _e3309_.member, _e769_.z, _e769_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8107_ = vec4<f32>(_e769_.x, _e769_.y, _e3309_.member, _e769_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8107_ = vec4<f32>(_e769_.x, _e769_.y, _e769_.z, _e3309_.member);
                                                            break;
                                                        }
                                                    }
                                                    let _e3338_ = phi_8107_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_8118_ = vec4<f32>(_e3309_.member_1_, _e765_.y, _e765_.z, _e765_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8118_ = vec4<f32>(_e765_.x, _e3309_.member_1_, _e765_.z, _e765_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8118_ = vec4<f32>(_e765_.x, _e765_.y, _e3309_.member_1_, _e765_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8118_ = vec4<f32>(_e765_.x, _e765_.y, _e765_.z, _e3309_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3361_ = phi_8118_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_8129_ = vec4<f32>(_e3309_.member_2_, _e785_.y, _e785_.z, _e785_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8129_ = vec4<f32>(_e785_.x, _e3309_.member_2_, _e785_.z, _e785_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8129_ = vec4<f32>(_e785_.x, _e785_.y, _e3309_.member_2_, _e785_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8129_ = vec4<f32>(_e785_.x, _e785_.y, _e785_.z, _e3309_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3384_ = phi_8129_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_8140_ = vec4<f32>(_e3309_.member_3_, _e781_.y, _e781_.z, _e781_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8140_ = vec4<f32>(_e781_.x, _e3309_.member_3_, _e781_.z, _e781_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8140_ = vec4<f32>(_e781_.x, _e781_.y, _e3309_.member_3_, _e781_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8140_ = vec4<f32>(_e781_.x, _e781_.y, _e781_.z, _e3309_.member_3_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3407_ = phi_8140_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_8151_ = vec4<f32>(_e3309_.member_4_, _e777_.y, _e777_.z, _e777_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8151_ = vec4<f32>(_e777_.x, _e3309_.member_4_, _e777_.z, _e777_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8151_ = vec4<f32>(_e777_.x, _e777_.y, _e3309_.member_4_, _e777_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8151_ = vec4<f32>(_e777_.x, _e777_.y, _e777_.z, _e3309_.member_4_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3430_ = phi_8151_;
                                                    switch bitcast<i32>(_e791_) {
                                                        case 0: {
                                                            phi_8162_ = vec4<f32>(_e3309_.member_5_, _e773_.y, _e773_.z, _e773_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8162_ = vec4<f32>(_e773_.x, _e3309_.member_5_, _e773_.z, _e773_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8162_ = vec4<f32>(_e773_.x, _e773_.y, _e3309_.member_5_, _e773_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8162_ = vec4<f32>(_e773_.x, _e773_.y, _e773_.z, _e3309_.member_5_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3453_ = phi_8162_;
                                                    phi_9958_ = _e2537_;
                                                    phi_8163_ = _e3361_;
                                                    phi_8164_ = _e3338_;
                                                    phi_8165_ = _e3453_;
                                                    phi_8166_ = _e3430_;
                                                    phi_8167_ = _e3407_;
                                                    phi_8168_ = _e3384_;
                                                }
                                                let _e3455_ = phi_9958_;
                                                let _e3457_ = phi_8163_;
                                                let _e3459_ = phi_8164_;
                                                let _e3461_ = phi_8165_;
                                                let _e3463_ = phi_8166_;
                                                let _e3465_ = phi_8167_;
                                                let _e3467_ = phi_8168_;
                                                phi_9957_ = _e3455_;
                                                phi_1354_ = _e3457_;
                                                phi_1357_ = _e2367_;
                                                phi_1359_ = _e3459_;
                                                phi_1361_ = _e2344_;
                                                phi_1363_ = _e3461_;
                                                phi_1365_ = _e2459_;
                                                phi_1367_ = _e3463_;
                                                phi_1369_ = _e2436_;
                                                phi_1371_ = _e3465_;
                                                phi_1373_ = _e2413_;
                                                phi_1375_ = _e3467_;
                                                phi_1377_ = _e2390_;
                                                phi_1379_ = (_e789_ + 1u);
                                            } else {
                                                phi_9957_ = _e763_;
                                                phi_1354_ = vec4<f32>();
                                                phi_1357_ = vec4<f32>();
                                                phi_1359_ = vec4<f32>();
                                                phi_1361_ = vec4<f32>();
                                                phi_1363_ = vec4<f32>();
                                                phi_1365_ = vec4<f32>();
                                                phi_1367_ = vec4<f32>();
                                                phi_1369_ = vec4<f32>();
                                                phi_1371_ = vec4<f32>();
                                                phi_1373_ = vec4<f32>();
                                                phi_1375_ = vec4<f32>();
                                                phi_1377_ = vec4<f32>();
                                                phi_1379_ = u32();
                                            }
                                            let _e3470_ = phi_9957_;
                                            let _e3472_ = phi_1354_;
                                            let _e3474_ = phi_1357_;
                                            let _e3476_ = phi_1359_;
                                            let _e3478_ = phi_1361_;
                                            let _e3480_ = phi_1363_;
                                            let _e3482_ = phi_1365_;
                                            let _e3484_ = phi_1367_;
                                            let _e3486_ = phi_1369_;
                                            let _e3488_ = phi_1371_;
                                            let _e3490_ = phi_1373_;
                                            let _e3492_ = phi_1375_;
                                            let _e3494_ = phi_1377_;
                                            let _e3496_ = phi_1379_;
                                            phi_9350_ = _e3470_;
                                            phi_1353_ = _e3472_;
                                            phi_1356_ = _e3474_;
                                            phi_1358_ = _e3476_;
                                            phi_1360_ = _e3478_;
                                            phi_1362_ = _e3480_;
                                            phi_1364_ = _e3482_;
                                            phi_1366_ = _e3484_;
                                            phi_1368_ = _e3486_;
                                            phi_1370_ = _e3488_;
                                            phi_1372_ = _e3490_;
                                            phi_1374_ = _e3492_;
                                            phi_1376_ = _e3494_;
                                            phi_1378_ = _e3496_;
                                            phi_9956_ = _e3470_;
                                            if !(_e790_) {
                                                break;
                                            }
                                        }
                                        let _e3499_ = phi_9956_;
                                        phi_10197_ = _e3499_;
                                        if _e3499_ {
                                            break;
                                        }
                                        if _e366_ {
                                            let _e3500_ = (_e706_ < _e128_);
                                            if _e3500_ {
                                                if _e3500_ {
                                                } else {
                                                    phi_10197_ = true;
                                                    break;
                                                }
                                                let _e3504_ = local_4_;
                                                y_s_outputs.member[_e706_] = _e3504_;
                                            }
                                            let _e3505_ = (_e706_ < _e130_);
                                            if _e3505_ {
                                                if _e3505_ {
                                                } else {
                                                    phi_10197_ = true;
                                                    break;
                                                }
                                                let _e3509_ = local_5_;
                                                e_outputs.member[_e706_] = _e3509_;
                                            }
                                            if _e157_ {
                                            } else {
                                                let _e3510_ = (_e706_ + 1u);
                                                let _e3511_ = (_e3510_ < _e128_);
                                                if _e3511_ {
                                                    if _e3511_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    let _e3515_ = local_6_;
                                                    y_s_outputs.member[_e3510_] = _e3515_;
                                                }
                                                let _e3516_ = (_e3510_ < _e130_);
                                                if _e3516_ {
                                                    if _e3516_ {
                                                    } else {
                                                        phi_10197_ = true;
                                                        break;
                                                    }
                                                    let _e3520_ = local_7_;
                                                    e_outputs.member[_e3510_] = _e3520_;
                                                }
                                            }
                                        }
                                        phi_10198_ = _e3499_;
                                        let _e4436_ = local_40_;
                                        phi_563_ = _e4436_;
                                        let _e4439_ = local_41_;
                                        phi_566_ = _e4439_;
                                        let _e4442_ = local_42_;
                                        phi_568_ = _e4442_;
                                        let _e4445_ = local_43_;
                                        phi_570_ = _e4445_;
                                        let _e4448_ = local_44_;
                                        phi_572_ = _e4448_;
                                        let _e4451_ = local_45_;
                                        phi_574_ = _e4451_;
                                        let _e4454_ = local_46_;
                                        phi_576_ = _e4454_;
                                        let _e4457_ = local_47_;
                                        phi_578_ = _e4457_;
                                        phi_580_ = (_e362_ + 1u);
                                    } else {
                                        phi_10198_ = _e344_;
                                        phi_563_ = vec4<f32>();
                                        phi_566_ = vec4<f32>();
                                        phi_568_ = vec4<f32>();
                                        phi_570_ = vec4<f32>();
                                        phi_572_ = vec4<f32>();
                                        phi_574_ = vec4<f32>();
                                        phi_576_ = vec4<f32>();
                                        phi_578_ = vec4<f32>();
                                        phi_580_ = u32();
                                    }
                                    let _e3523_ = phi_10198_;
                                    let _e3525_ = phi_563_;
                                    let _e3527_ = phi_566_;
                                    let _e3529_ = phi_568_;
                                    let _e3531_ = phi_570_;
                                    let _e3533_ = phi_572_;
                                    let _e3535_ = phi_574_;
                                    let _e3537_ = phi_576_;
                                    let _e3539_ = phi_578_;
                                    let _e3541_ = phi_580_;
                                    phi_9439_ = _e3523_;
                                    phi_562_ = _e3525_;
                                    phi_565_ = _e3527_;
                                    phi_567_ = _e3529_;
                                    phi_569_ = _e3531_;
                                    phi_571_ = _e3533_;
                                    phi_573_ = _e3535_;
                                    phi_575_ = _e3537_;
                                    phi_577_ = _e3539_;
                                    phi_579_ = _e3541_;
                                    phi_10197_ = _e3523_;
                                    if !(_e363_) {
                                        break;
                                    }
                                }
                                let _e3544_ = phi_10197_;
                                if _e3544_ {
                                    break;
                                }
                                if (_e132_ == 0u) {
                                    let _e3547_ = (_e270_ + (_e285_ * 8u));
                                    let _e3549_ = local_8_;
                                    let _e3551_ = bitcast<u32>(_e3549_.x);
                                    let _e3552_ = (_e3551_ & 2139095040u);
                                    if (_e3552_ == 2139095040u) {
                                        phi_8236_ = true;
                                    } else {
                                        phi_8236_ = (_e3552_ == 0u);
                                    }
                                    let _e3556_ = phi_8236_;
                                    let _e3560_ = local_9_;
                                    let _e3562_ = bitcast<u32>(_e3560_.y);
                                    let _e3563_ = (_e3562_ & 2139095040u);
                                    if (_e3563_ == 2139095040u) {
                                        phi_8253_ = true;
                                    } else {
                                        phi_8253_ = (_e3563_ == 0u);
                                    }
                                    let _e3567_ = phi_8253_;
                                    let _e3571_ = local_10_;
                                    let _e3573_ = bitcast<u32>(_e3571_.z);
                                    let _e3574_ = (_e3573_ & 2139095040u);
                                    if (_e3574_ == 2139095040u) {
                                        phi_8270_ = true;
                                    } else {
                                        phi_8270_ = (_e3574_ == 0u);
                                    }
                                    let _e3578_ = phi_8270_;
                                    let _e3582_ = local_11_;
                                    let _e3584_ = bitcast<u32>(_e3582_.w);
                                    let _e3585_ = (_e3584_ & 2139095040u);
                                    if (_e3585_ == 2139095040u) {
                                        phi_8287_ = true;
                                    } else {
                                        phi_8287_ = (_e3585_ == 0u);
                                    }
                                    let _e3589_ = phi_8287_;
                                    let _e3593_ = (_e3547_ < _e126_);
                                    if _e3593_ {
                                        if _e3593_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3547_] = vec4<f32>(bitcast<f32>(select(_e3551_, 0u, _e3556_)), bitcast<f32>(select(_e3562_, 0u, _e3567_)), bitcast<f32>(select(_e3573_, 0u, _e3578_)), bitcast<f32>(select(_e3584_, 0u, _e3589_)));
                                    }
                                    let _e3596_ = (_e3547_ + 1u);
                                    let _e3598_ = local_12_;
                                    let _e3600_ = bitcast<u32>(_e3598_.x);
                                    let _e3601_ = (_e3600_ & 2139095040u);
                                    if (_e3601_ == 2139095040u) {
                                        phi_8316_ = true;
                                    } else {
                                        phi_8316_ = (_e3601_ == 0u);
                                    }
                                    let _e3605_ = phi_8316_;
                                    let _e3609_ = local_13_;
                                    let _e3611_ = bitcast<u32>(_e3609_.y);
                                    let _e3612_ = (_e3611_ & 2139095040u);
                                    if (_e3612_ == 2139095040u) {
                                        phi_8333_ = true;
                                    } else {
                                        phi_8333_ = (_e3612_ == 0u);
                                    }
                                    let _e3616_ = phi_8333_;
                                    let _e3620_ = local_14_;
                                    let _e3622_ = bitcast<u32>(_e3620_.z);
                                    let _e3623_ = (_e3622_ & 2139095040u);
                                    if (_e3623_ == 2139095040u) {
                                        phi_8350_ = true;
                                    } else {
                                        phi_8350_ = (_e3623_ == 0u);
                                    }
                                    let _e3627_ = phi_8350_;
                                    let _e3631_ = local_15_;
                                    let _e3633_ = bitcast<u32>(_e3631_.w);
                                    let _e3634_ = (_e3633_ & 2139095040u);
                                    if (_e3634_ == 2139095040u) {
                                        phi_8367_ = true;
                                    } else {
                                        phi_8367_ = (_e3634_ == 0u);
                                    }
                                    let _e3638_ = phi_8367_;
                                    let _e3642_ = (_e3596_ < _e126_);
                                    if _e3642_ {
                                        if _e3642_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3596_] = vec4<f32>(bitcast<f32>(select(_e3600_, 0u, _e3605_)), bitcast<f32>(select(_e3611_, 0u, _e3616_)), bitcast<f32>(select(_e3622_, 0u, _e3627_)), bitcast<f32>(select(_e3633_, 0u, _e3638_)));
                                    }
                                    let _e3645_ = (_e3547_ + 2u);
                                    let _e3647_ = local_16_;
                                    let _e3649_ = bitcast<u32>(_e3647_.x);
                                    let _e3650_ = (_e3649_ & 2139095040u);
                                    if (_e3650_ == 2139095040u) {
                                        phi_8396_ = true;
                                    } else {
                                        phi_8396_ = (_e3650_ == 0u);
                                    }
                                    let _e3654_ = phi_8396_;
                                    let _e3658_ = local_17_;
                                    let _e3660_ = bitcast<u32>(_e3658_.y);
                                    let _e3661_ = (_e3660_ & 2139095040u);
                                    if (_e3661_ == 2139095040u) {
                                        phi_8413_ = true;
                                    } else {
                                        phi_8413_ = (_e3661_ == 0u);
                                    }
                                    let _e3665_ = phi_8413_;
                                    let _e3669_ = local_18_;
                                    let _e3671_ = bitcast<u32>(_e3669_.z);
                                    let _e3672_ = (_e3671_ & 2139095040u);
                                    if (_e3672_ == 2139095040u) {
                                        phi_8430_ = true;
                                    } else {
                                        phi_8430_ = (_e3672_ == 0u);
                                    }
                                    let _e3676_ = phi_8430_;
                                    let _e3680_ = local_19_;
                                    let _e3682_ = bitcast<u32>(_e3680_.w);
                                    let _e3683_ = (_e3682_ & 2139095040u);
                                    if (_e3683_ == 2139095040u) {
                                        phi_8447_ = true;
                                    } else {
                                        phi_8447_ = (_e3683_ == 0u);
                                    }
                                    let _e3687_ = phi_8447_;
                                    let _e3691_ = (_e3645_ < _e126_);
                                    if _e3691_ {
                                        if _e3691_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3645_] = vec4<f32>(bitcast<f32>(select(_e3649_, 0u, _e3654_)), bitcast<f32>(select(_e3660_, 0u, _e3665_)), bitcast<f32>(select(_e3671_, 0u, _e3676_)), bitcast<f32>(select(_e3682_, 0u, _e3687_)));
                                    }
                                    let _e3694_ = (_e3547_ + 3u);
                                    let _e3696_ = local_20_;
                                    let _e3698_ = bitcast<u32>(_e3696_.x);
                                    let _e3699_ = (_e3698_ & 2139095040u);
                                    if (_e3699_ == 2139095040u) {
                                        phi_8476_ = true;
                                    } else {
                                        phi_8476_ = (_e3699_ == 0u);
                                    }
                                    let _e3703_ = phi_8476_;
                                    let _e3707_ = local_21_;
                                    let _e3709_ = bitcast<u32>(_e3707_.y);
                                    let _e3710_ = (_e3709_ & 2139095040u);
                                    if (_e3710_ == 2139095040u) {
                                        phi_8493_ = true;
                                    } else {
                                        phi_8493_ = (_e3710_ == 0u);
                                    }
                                    let _e3714_ = phi_8493_;
                                    let _e3718_ = local_22_;
                                    let _e3720_ = bitcast<u32>(_e3718_.z);
                                    let _e3721_ = (_e3720_ & 2139095040u);
                                    if (_e3721_ == 2139095040u) {
                                        phi_8510_ = true;
                                    } else {
                                        phi_8510_ = (_e3721_ == 0u);
                                    }
                                    let _e3725_ = phi_8510_;
                                    let _e3729_ = local_23_;
                                    let _e3731_ = bitcast<u32>(_e3729_.w);
                                    let _e3732_ = (_e3731_ & 2139095040u);
                                    if (_e3732_ == 2139095040u) {
                                        phi_8527_ = true;
                                    } else {
                                        phi_8527_ = (_e3732_ == 0u);
                                    }
                                    let _e3736_ = phi_8527_;
                                    let _e3740_ = (_e3694_ < _e126_);
                                    if _e3740_ {
                                        if _e3740_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3694_] = vec4<f32>(bitcast<f32>(select(_e3698_, 0u, _e3703_)), bitcast<f32>(select(_e3709_, 0u, _e3714_)), bitcast<f32>(select(_e3720_, 0u, _e3725_)), bitcast<f32>(select(_e3731_, 0u, _e3736_)));
                                    }
                                    let _e3743_ = (_e3547_ + 4u);
                                    let _e3745_ = local_24_;
                                    let _e3747_ = bitcast<u32>(_e3745_.x);
                                    let _e3748_ = (_e3747_ & 2139095040u);
                                    if (_e3748_ == 2139095040u) {
                                        phi_8556_ = true;
                                    } else {
                                        phi_8556_ = (_e3748_ == 0u);
                                    }
                                    let _e3752_ = phi_8556_;
                                    let _e3756_ = local_25_;
                                    let _e3758_ = bitcast<u32>(_e3756_.y);
                                    let _e3759_ = (_e3758_ & 2139095040u);
                                    if (_e3759_ == 2139095040u) {
                                        phi_8573_ = true;
                                    } else {
                                        phi_8573_ = (_e3759_ == 0u);
                                    }
                                    let _e3763_ = phi_8573_;
                                    let _e3767_ = local_26_;
                                    let _e3769_ = bitcast<u32>(_e3767_.z);
                                    let _e3770_ = (_e3769_ & 2139095040u);
                                    if (_e3770_ == 2139095040u) {
                                        phi_8590_ = true;
                                    } else {
                                        phi_8590_ = (_e3770_ == 0u);
                                    }
                                    let _e3774_ = phi_8590_;
                                    let _e3778_ = local_27_;
                                    let _e3780_ = bitcast<u32>(_e3778_.w);
                                    let _e3781_ = (_e3780_ & 2139095040u);
                                    if (_e3781_ == 2139095040u) {
                                        phi_8607_ = true;
                                    } else {
                                        phi_8607_ = (_e3781_ == 0u);
                                    }
                                    let _e3785_ = phi_8607_;
                                    let _e3789_ = (_e3743_ < _e126_);
                                    if _e3789_ {
                                        if _e3789_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3743_] = vec4<f32>(bitcast<f32>(select(_e3747_, 0u, _e3752_)), bitcast<f32>(select(_e3758_, 0u, _e3763_)), bitcast<f32>(select(_e3769_, 0u, _e3774_)), bitcast<f32>(select(_e3780_, 0u, _e3785_)));
                                    }
                                    let _e3792_ = (_e3547_ + 5u);
                                    let _e3794_ = local_28_;
                                    let _e3796_ = bitcast<u32>(_e3794_.x);
                                    let _e3797_ = (_e3796_ & 2139095040u);
                                    if (_e3797_ == 2139095040u) {
                                        phi_8636_ = true;
                                    } else {
                                        phi_8636_ = (_e3797_ == 0u);
                                    }
                                    let _e3801_ = phi_8636_;
                                    let _e3805_ = local_29_;
                                    let _e3807_ = bitcast<u32>(_e3805_.y);
                                    let _e3808_ = (_e3807_ & 2139095040u);
                                    if (_e3808_ == 2139095040u) {
                                        phi_8653_ = true;
                                    } else {
                                        phi_8653_ = (_e3808_ == 0u);
                                    }
                                    let _e3812_ = phi_8653_;
                                    let _e3816_ = local_30_;
                                    let _e3818_ = bitcast<u32>(_e3816_.z);
                                    let _e3819_ = (_e3818_ & 2139095040u);
                                    if (_e3819_ == 2139095040u) {
                                        phi_8670_ = true;
                                    } else {
                                        phi_8670_ = (_e3819_ == 0u);
                                    }
                                    let _e3823_ = phi_8670_;
                                    let _e3827_ = local_31_;
                                    let _e3829_ = bitcast<u32>(_e3827_.w);
                                    let _e3830_ = (_e3829_ & 2139095040u);
                                    if (_e3830_ == 2139095040u) {
                                        phi_8687_ = true;
                                    } else {
                                        phi_8687_ = (_e3830_ == 0u);
                                    }
                                    let _e3834_ = phi_8687_;
                                    let _e3838_ = (_e3792_ < _e126_);
                                    if _e3838_ {
                                        if _e3838_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3792_] = vec4<f32>(bitcast<f32>(select(_e3796_, 0u, _e3801_)), bitcast<f32>(select(_e3807_, 0u, _e3812_)), bitcast<f32>(select(_e3818_, 0u, _e3823_)), bitcast<f32>(select(_e3829_, 0u, _e3834_)));
                                    }
                                    let _e3841_ = (_e3547_ + 6u);
                                    let _e3843_ = local_32_;
                                    let _e3845_ = bitcast<u32>(_e3843_.x);
                                    let _e3846_ = (_e3845_ & 2139095040u);
                                    if (_e3846_ == 2139095040u) {
                                        phi_8716_ = true;
                                    } else {
                                        phi_8716_ = (_e3846_ == 0u);
                                    }
                                    let _e3850_ = phi_8716_;
                                    let _e3854_ = local_33_;
                                    let _e3856_ = bitcast<u32>(_e3854_.y);
                                    let _e3857_ = (_e3856_ & 2139095040u);
                                    if (_e3857_ == 2139095040u) {
                                        phi_8733_ = true;
                                    } else {
                                        phi_8733_ = (_e3857_ == 0u);
                                    }
                                    let _e3861_ = phi_8733_;
                                    let _e3865_ = local_34_;
                                    let _e3867_ = bitcast<u32>(_e3865_.z);
                                    let _e3868_ = (_e3867_ & 2139095040u);
                                    if (_e3868_ == 2139095040u) {
                                        phi_8750_ = true;
                                    } else {
                                        phi_8750_ = (_e3868_ == 0u);
                                    }
                                    let _e3872_ = phi_8750_;
                                    let _e3876_ = local_35_;
                                    let _e3878_ = bitcast<u32>(_e3876_.w);
                                    let _e3879_ = (_e3878_ & 2139095040u);
                                    if (_e3879_ == 2139095040u) {
                                        phi_8767_ = true;
                                    } else {
                                        phi_8767_ = (_e3879_ == 0u);
                                    }
                                    let _e3883_ = phi_8767_;
                                    let _e3887_ = (_e3841_ < _e126_);
                                    if _e3887_ {
                                        if _e3887_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3841_] = vec4<f32>(bitcast<f32>(select(_e3845_, 0u, _e3850_)), bitcast<f32>(select(_e3856_, 0u, _e3861_)), bitcast<f32>(select(_e3867_, 0u, _e3872_)), bitcast<f32>(select(_e3878_, 0u, _e3883_)));
                                    }
                                    let _e3890_ = (_e3547_ + 7u);
                                    let _e3892_ = local_36_;
                                    let _e3894_ = bitcast<u32>(_e3892_.x);
                                    let _e3895_ = (_e3894_ & 2139095040u);
                                    if (_e3895_ == 2139095040u) {
                                        phi_8796_ = true;
                                    } else {
                                        phi_8796_ = (_e3895_ == 0u);
                                    }
                                    let _e3899_ = phi_8796_;
                                    let _e3903_ = local_37_;
                                    let _e3905_ = bitcast<u32>(_e3903_.y);
                                    let _e3906_ = (_e3905_ & 2139095040u);
                                    if (_e3906_ == 2139095040u) {
                                        phi_8813_ = true;
                                    } else {
                                        phi_8813_ = (_e3906_ == 0u);
                                    }
                                    let _e3910_ = phi_8813_;
                                    let _e3914_ = local_38_;
                                    let _e3916_ = bitcast<u32>(_e3914_.z);
                                    let _e3917_ = (_e3916_ & 2139095040u);
                                    if (_e3917_ == 2139095040u) {
                                        phi_8830_ = true;
                                    } else {
                                        phi_8830_ = (_e3917_ == 0u);
                                    }
                                    let _e3921_ = phi_8830_;
                                    let _e3925_ = local_39_;
                                    let _e3927_ = bitcast<u32>(_e3925_.w);
                                    let _e3928_ = (_e3927_ & 2139095040u);
                                    if (_e3928_ == 2139095040u) {
                                        phi_8847_ = true;
                                    } else {
                                        phi_8847_ = (_e3928_ == 0u);
                                    }
                                    let _e3932_ = phi_8847_;
                                    let _e3936_ = (_e3890_ < _e126_);
                                    if _e3936_ {
                                        if _e3936_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3890_] = vec4<f32>(bitcast<f32>(select(_e3894_, 0u, _e3899_)), bitcast<f32>(select(_e3905_, 0u, _e3910_)), bitcast<f32>(select(_e3916_, 0u, _e3921_)), bitcast<f32>(select(_e3927_, 0u, _e3932_)));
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
fn strip_ds_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
