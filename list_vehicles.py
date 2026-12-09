"""List all available vehicle blueprints in CARLA"""
import carla

def main():
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    
    blueprint_library = world.get_blueprint_library()
    all_vehicles = blueprint_library.filter('vehicle.*')
    
    # Separate by wheel count
    four_wheeled = []
    two_wheeled = []
    other = []
    
    for bp in all_vehicles:
        wheels = int(bp.get_attribute('number_of_wheels'))
        if wheels == 4:
            four_wheeled.append(bp.id)
        elif wheels == 2:
            two_wheeled.append(bp.id)
        else:
            other.append(bp.id)
    
    print(f"\n=== 4-Wheeled Vehicles ({len(four_wheeled)}) ===")
    for name in sorted(four_wheeled):
        print(f"  {name}")
    
    print(f"\n=== 2-Wheeled Vehicles ({len(two_wheeled)}) ===")
    for name in sorted(two_wheeled):
        print(f"  {name}")
    
    if other:
        print(f"\n=== Other ({len(other)}) ===")
        for name in sorted(other):
            print(f"  {name}")

if __name__ == "__main__":
    main()

